"""Publish the initial individual policy without changing model aliases."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

NAME = 'transfermarkt-depreciacion-modelo'
TAG = 'pset4.individual_policy_v1'
EXPECTED = {
    '1': ('champion', 'random_forest_CORE_023_sin_balanceo', 'f988a574d9204765bbd1e7432ac5810f'),
    '2': ('challenger', 'hgb_CORE_default', '0f21c335969841cf806fe58bd502b658'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(client, path, evidence):
    raw = path.read_bytes()
    policy = json.loads(raw)
    require(policy['model_name'] == NAME and policy['schema_version'] == 1, 'Invalid policy identity')
    require(policy['calibration'] == 'OOF 2018-2021' and policy['comparison'] == '>=' and
            policy['economic_score'] == 'p * MARKET_VALUE_IN_EUR', 'Unexpected policy definition')
    require(set(policy['versions']) == set(EXPECTED), 'Unexpected versions')
    with evidence.open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 4, 'Expected four holdout results')
    prepared = []
    for version, (alias, model_id, run_id) in EXPECTED.items():
        settings = policy['versions'][version]
        require(settings['model_id'] == model_id, 'Model ID mismatch')
        p, s, sd = (float(settings[k]) for k in ('probability_threshold', 'economic_threshold_eur', 'cv_reduction_sd'))
        require(all(map(math.isfinite, (p, s, sd))) and 0 <= p <= 1 and s >= 0 and sd >= 0, 'Invalid thresholds')
        current = client.get_model_version(NAME, version)
        require(current.status == 'READY' and current.run_id == run_id and
                current.tags.get('finalista_id') == model_id, 'Registry identity mismatch')
        require(str(client.get_model_version_by_alias(NAME, alias).version) == version, 'Unexpected initial alias')
        result = {}
        for kind, threshold in [('clasificacion', p), ('priorizacion', s)]:
            matching = [r for r in rows if r['version'] == version and r['politica'] == kind]
            require(len(matching) == 1, 'Missing or duplicate holdout result')
            r = matching[0]
            require(r['modelo'] == model_id and int(r['n']) == 63083 and
                    math.isclose(float(r['umbral']), threshold, rel_tol=1e-12, abs_tol=1e-12), 'Holdout policy mismatch')
            n, k = int(r['n_alertas']), int(r['n_alertas_heuristica'])
            reduction = float(r['reduccion_no_alertada'])
            require(0 <= n <= 63083 and 0 < k <= 63083 and math.isfinite(reduction), 'Invalid holdout metrics')
            result[kind] = {'alerts': n, 'heuristic_alerts': k, 'reduction': reduction}
        economic = result['priorizacion']
        payload = {
            'schema_version': 1, 'model_name': NAME, 'model_version': version, 'run_id': run_id,
            'model_id': model_id, 'calibration': policy['calibration'], 'comparison': '>=',
            'probability_threshold': p, 'economic_threshold_eur': s, 'cv_reduction_sd': sd,
            'economic_score': policy['economic_score'], 'policy_sha256': hashlib.sha256(raw).hexdigest(),
            'holdout_evidence_sha256': hashlib.sha256(evidence.read_bytes()).hexdigest(),
            'historical_holdout': result,
            'capacity_exceeded_holdout': economic['alerts'] > economic['heuristic_alerts'],
            'status': 'initial_policy',
        }
        value = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
        old = current.tags.get(TAG)
        require(old is None or old == value, f'Policy already differs for version {version}; refusing overwrite')
        prepared.append((version, value, old is not None))
    return prepared


def main():
    from mlflow import MlflowClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uri', default='http://localhost:5000')
    parser.add_argument('--policy', type=Path, default=Path('config/politica_inicial.json'))
    parser.add_argument('--evidence', type=Path, default=Path('outputs/csvs/04_politica_individual_holdout.csv'))
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    client = MlflowClient(tracking_uri=args.uri, registry_uri=args.uri)
    prepared = prepare(client, args.policy, args.evidence)
    for version, value, exists in prepared:
        print(f'Version {version}: {"already registered" if exists else "ready to publish"}')
        print(json.dumps(json.loads(value), indent=2))
    if not args.apply:
        print('Dry run. No changes.')
        return
    for version, value, exists in prepared:
        if not exists:
            client.set_model_version_tag(NAME, version, TAG, value)
        require(client.get_model_version(NAME, version).tags.get(TAG) == value, 'Policy verification failed')
    for version, (alias, _, _) in EXPECTED.items():
        require(str(client.get_model_version_by_alias(NAME, alias).version) == version, 'Alias changed unexpectedly')
    print('Policies verified. No alias changes or new training.')


if __name__ == '__main__':
    main()

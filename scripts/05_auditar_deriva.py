"""Audit natural drift using original data and independent Gold counts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["PLAYER_ID", "VALUATION_DATE"]
F = ["N_TRANSFER_HIST", "N_CLUBES_DESTINO_HIST", "TIENE_TRANSFER_HIST",
     "CLUB_N_JUGADORES_VALORADOS", "LIGA_N_JUGADORES_VALORADOS"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def historical_counts(base, transfers):
    # Independently count events with strictly earlier dates.
    grouped = transfers.groupby("PLAYER_ID")["TRANSFER_DATE"]
    dates = {k: np.sort(v.to_numpy(dtype="datetime64[ns]")) for k, v in grouped}
    empty = np.array([], dtype="datetime64[ns]")
    result = np.zeros(len(base), dtype=np.int64)
    for k, g in base.groupby("PLAYER_ID", sort=False):
        result[g.index] = np.searchsorted(dates.get(k, empty),
            g.VALUATION_DATE.to_numpy(dtype="datetime64[ns]"), side="left")
    return result


def compare(a, b):
    return np.isclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                      rtol=0, atol=0, equal_nan=True)


def main(args):
    root = args.reference / "data"
    dataset = root / "processed/08_dataset_modelo.csv"
    splitpath = root / "processed/09_split_manifest.csv"
    protocol = json.loads((root / "processed/09_protocolo.json").read_text())
    require(sha(dataset) == protocol["sha256_dataset"], "Dataset hash mismatch")
    require(sha(splitpath) == protocol["sha256_split"], "Split hash mismatch")
    d = pd.read_csv(dataset, usecols=KEY+F, parse_dates=["VALUATION_DATE"])
    split = pd.read_csv(splitpath, usecols=KEY+["split"], parse_dates=["VALUATION_DATE"])
    require(d[KEY].equals(split[KEY]) and not d.duplicated(KEY).any(), "Key mismatch")
    d["split"] = split["split"]
    d = d.loc[d.VALUATION_DATE.ge(pd.Timestamp(protocol["inicio"]))].reset_index(drop=True)
    d["lote"] = d.VALUATION_DATE.dt.to_period("Q").astype(str)
    tr = pd.read_csv(root/"gold/fact_transfer.csv",
                     usecols=["PLAYER_ID","TRANSFER_DATE","TO_CLUB_ID"],
                     parse_dates=["TRANSFER_DATE"])
    v = pd.read_csv(root/"gold/fact_player_valuation.csv",
                    usecols=KEY+["CLUB_ID","COMPETITION_ID"],
                    parse_dates=["VALUATION_DATE"])
    require(not v.duplicated(KEY).any(), "Duplicate Gold valuation key")
    require(tr.TRANSFER_DATE.notna().all(), "Missing transfer date")
    tr = tr.sort_values("TRANSFER_DATE")
    expected = historical_counts(d, tr)
    expected_dest = historical_counts(d, tr.drop_duplicates(["PLAYER_ID","TO_CLUB_ID"]))
    d["match_transfer"] = compare(d.N_TRANSFER_HIST, expected)
    d["match_dest"] = compare(d.N_CLUBES_DESTINO_HIST, expected_dest)
    d["match_flag"] = compare(d.TIENE_TRANSFER_HIST, expected > 0)
    cutoff = pd.Timestamp(protocol["corte"])
    groups = [("train_global", d[d.split.eq("train")])]
    groups += [(q,g) for q,g in d.groupby("lote") if g.VALUATION_DATE.min()>=pd.Timestamp(protocol["inicio"])]
    rows=[]
    for q,g in groups:
        for f in F:
            x=g[f]; valid=x.dropna()
            rows.append(dict(lote=q,feature=f,n=len(g),missing=x.isna().mean(),
                zero=x.eq(0).mean(), positive=x.gt(0).mean(),
                median=valid.median(),p90=valid.quantile(.9),max=valid.max()))
    profile=pd.DataFrame(rows)
    checks=d.groupby("lote").agg(n=("PLAYER_ID","size"),
        transfer_mismatch=("match_transfer",lambda x:(~x).sum()),
        destination_mismatch=("match_dest",lambda x:(~x).sum()),
        flag_mismatch=("match_flag",lambda x:(~x).sum())).reset_index()
    # Independently reconstruct context at two dates per production quarter.
    # Keep all same-day valuations, then the most recent per player within 365 days.
    context=[]
    for q,g in d[d.VALUATION_DATE.ge(cutoff)].groupby("lote"):
        dates=g.VALUATION_DATE.value_counts()
        chosen=sorted(set([dates.index[0],g.VALUATION_DATE.sort_values().iloc[len(g)//2]]))
        for day in chosen:
            active=v[v.VALUATION_DATE.between(day-pd.Timedelta(days=365),day)]
            active=active.sort_values("VALUATION_DATE").drop_duplicates("PLAYER_ID",keep="last")
            today=g[g.VALUATION_DATE.eq(day)].merge(v,on=KEY,how="left",validate="one_to_one",indicator=True)
            require(today._merge.eq("both").all(), "Missing valuation in Gold")
            for key,feature in [("CLUB_ID",F[3]),("COMPETITION_ID",F[4])]:
                counts=active[key].value_counts()
                exp=today[key].map(counts)-1
                same=compare(today[feature],exp)
                context.append(dict(lote=q,date=day.date(),feature=feature,n=len(today),
                                    mismatches=int((~same).sum())))
    ctx=pd.DataFrame(context)
    coverage=[]
    for table,frame,date in [("transfer",tr,"TRANSFER_DATE"),("valuation",v,"VALUATION_DATE")]:
        for q,g in frame.groupby(frame[date].dt.to_period("Q")):
            coverage.append(dict(source=table,lote=str(q),records=len(g),players=g.PLAYER_ID.nunique()))
    args.out.mkdir(parents=True,exist_ok=True)
    for name,frame in [("perfil",profile),("transferencias",checks),("contexto",ctx),
                       ("cobertura_gold",pd.DataFrame(coverage))]:
        frame.to_csv(args.out/f"05_auditoria_deriva_{name}.csv",index=False)
    print(profile[profile.lote.isin(["train_global","2023Q3","2024Q3","2025Q3","2026Q2"])].to_string(index=False))
    print("\nTransfer count mismatches:")
    print(checks.to_string(index=False))
    print("\nContext mismatches (sampled dates):")
    print(ctx.groupby("feature")[["n","mismatches"]].sum().to_string())
    print("\nNo labels, inference, fitting or Registry changes.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("--out",type=Path,default=Path("outputs/csvs"))
    main(parser.parse_args())

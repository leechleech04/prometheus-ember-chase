"""조정 결과 요약. 저장소 최상위 폴더에서 python -m algos.ppo.summarize"""
from pathlib import Path

import pandas as pd


def main():
    rows = []
    for path in sorted(Path("tuning_runs").glob("*/ppo/seed*/final.csv")):
        if path.parts[1] == "smoke":  # 파일 생성 확인용 짧은 실행
            continue
        f = pd.read_csv(path).set_index("stand_in")
        rows.append({
            "설정": path.parts[1], "시드": int(path.parent.name[4:]),
            "저지율": f["prevent_rate"].mean(), "포획률": f["catch_rate"].mean(),
            "C 저지율": f.loc["C", "prevent_rate"], "C 포획률": f.loc["C", "catch_rate"],
            "초": f["elapsed_sec"].iloc[0],
        })
    if not rows:
        raise SystemExit("tuning_runs/에 끝난 실행이 없다")
    table = pd.DataFrame(rows)
    fmt = {c: "{:.1%}".format for c in ("저지율", "포획률", "C 저지율", "C 포획률")}
    fmt["초"] = "{:.0f}".format
    print(table.to_string(index=False, formatters=fmt))
    print("\n시드 평균")
    print(table.groupby("설정").mean().drop(columns="시드").to_string(formatters=fmt))


if __name__ == "__main__":
    main()

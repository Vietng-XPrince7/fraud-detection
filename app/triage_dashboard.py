"""Report-only Streamlit demo of the verified AML triage queue."""

import json
from pathlib import Path

import streamlit as st

REPORT = Path(__file__).resolve().parents[1] / "reports" / "v2" / "m5_copilot" / "summary.json"


def evidence_graph(pack: dict) -> str:
    lines = ["digraph Evidence {", "rankdir=LR;", 'node [shape=box, style=rounded, fontname="sans-serif"];']
    for edge in pack["evidence_edges"]:
        src, dst = (json.dumps(edge[key]) for key in ("from_node", "to_node"))
        label = json.dumps(str(edge["orig_tx_id"]))
        lines.append(f"{src} -> {dst} [label={label}, color=slategray];")
    target = pack["target"]
    src, dst = (json.dumps(target[key]) for key in ("from_node", "to_node"))
    label = json.dumps(f"Target {target['tx_id']}")
    lines.append(f"{src} -> {dst} [label={label}, color=darkorange, penwidth=3];")
    return "\n".join([*lines, "}"])


def main() -> None:
    st.set_page_config(page_title="AML Triage | HI-Small", layout="wide")
    st.title("AML Triage")
    if not REPORT.is_file():
        st.error("Chưa có báo cáo Mốc 5. Chạy `python -m scripts.run_m5_copilot` để tạo dữ liệu demo.")
        return
    cases = [case for case in json.loads(REPORT.read_text(encoding="utf-8"))["cases"] if case["verification"]["passed"]]
    if not cases:
        st.info("Chưa có bản nháp SAR đã qua kiểm định trong báo cáo.")
        return
    st.caption(f"{len(cases)} giao dịch Test HI-Small trong mẫu benchmark. Hạng lấy từ toàn bộ hàng đợi Test theo ngày UTC.")
    days = sorted({case["evidence_pack"]["target"]["ts_utc"][:10] for case in cases})
    left, right = st.columns(2)
    day = left.selectbox("Ngày UTC", days, index=days.index("2022-09-09") if "2022-09-09" in days else 0)
    budget = right.selectbox("Ngân sách top-k", (25, 50, 100, 200), index=2)
    active = sorted((case for case in cases if case["evidence_pack"]["target"]["ts_utc"][:10] == day
                     and case["evidence_pack"]["rank"] <= budget), key=lambda case: case["evidence_pack"]["rank"])
    if not active:
        st.info("Mẫu benchmark không có giao dịch nằm trong ngân sách ngày này.")
        return
    queue = {case["evidence_pack"]["target"]["tx_id"]: case for case in active}
    rows = [{"Hạng": pack["rank"], "Giao dịch": pack["target"]["tx_id"],
             "Phương thức": pack["target"]["payment_format"], "USD": pack["target"]["amount_usd"],
             "Điểm ưu tiên": pack["priority_score"], "Xác suất GNN": pack["p_cal"]}
            for pack in (case["evidence_pack"] for case in active)]
    st.dataframe(rows, hide_index=True, column_config={
        "USD": st.column_config.NumberColumn(format="dollar"),
        "Điểm ưu tiên": st.column_config.NumberColumn(format="%.4f"),
        "Xác suất GNN": st.column_config.NumberColumn(format="percent"),
    })
    selected_id = st.selectbox("Giao dịch cần xem", list(queue),
                               format_func=lambda tx_id: f"{tx_id} · hạng {queue[tx_id]['evidence_pack']['rank']}")
    selected = queue[selected_id]
    pack = selected["evidence_pack"]
    graph, sar = st.tabs(("Subgraph bằng chứng", "Bản nháp SAR đã kiểm định"))
    with graph:
        st.caption("Cạnh cam là giao dịch đích. Nhãn cạnh là mã giao dịch.")
        st.graphviz_chart(evidence_graph(pack))
        st.write(pack["confidence_note"])
    with sar:
        st.markdown(selected["verified_sar_markdown"])
        st.download_button("Tải bản nháp Markdown", selected["verified_sar_markdown"],
                           file_name=f"tx_{selected_id}.md", mime="text/markdown")


if __name__ == "__main__":
    main()

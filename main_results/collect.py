"""Copy the five main-result exhibits from the study folders into main_results/ (run after the
study scripts; see main_results/README.md). Usage: python main_results/collect.py"""
import shutil

FILES = {
    "fig1_training_data_vs_exact.png": "4_simulation_study/figures/figP1_reference.png",
    "fig2_field_M1_vs_M3.png": "4_simulation_study/figures/figP3_field_c2.png",
    "table1_simulation.md": "4_simulation_study/figures/table_main.md",
    "fig3_real_heldout_runs.png": "5_real_data_study/figures/figR1_test_runs.png",
    "table2_real_data.md": "5_real_data_study/figures/table_main_real.md",
}
for dst, src in FILES.items():
    shutil.copy(src, "main_results/" + dst)
    print(f"{src} -> main_results/{dst}")

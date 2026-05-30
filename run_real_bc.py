from plot_and_run import save_dataframe
from real_data_experiments import run_breast_cancer_logistic_experiment

df_bc = run_breast_cancer_logistic_experiment(
    bits_list=(1, 2, 3, 4, 5),
    seed=42,
)

print(df_bc)
save_dataframe(df_bc, "outputs/breast_cancer_logistic.csv")
print("Saved to outputs/breast_cancer_logistic.csv")
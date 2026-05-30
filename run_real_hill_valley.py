from plot_and_run import save_dataframe
from real_data_experiments import run_hill_valley_logistic_experiment

df_hv = run_hill_valley_logistic_experiment(
    bits_list=(1, 2, 3, 4, 5),
    seed=333,
)

print(df_hv)
save_dataframe(df_hv, "outputs/hill_valley_logistic.csv")
print("Saved to outputs/hill_valley_logistic.csv")
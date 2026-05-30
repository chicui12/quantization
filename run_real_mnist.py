from plot_and_run import save_dataframe
from real_data_experiments import run_mnist_mlp_experiment

df_mnist = run_mnist_mlp_experiment(
    bits_list=(1, 2),
    hidden_units=128,
    seed=0,
    subset_train=5000,
    subset_test=1000,
)

print(df_mnist)
save_dataframe(df_mnist, "outputs/mnist_mlp.csv")
print("Saved to outputs/mnist_mlp.csv")
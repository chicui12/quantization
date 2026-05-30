from plot_and_run import save_dataframe
from real_data_experiments import (
    run_breast_cancer_logistic_experiment,
    run_mnist_mlp_experiment,
)

df_bc = run_breast_cancer_logistic_experiment(
    bits_list=(1, 2, 3, 4, 5),
    seed=0,
)
print("Breast Cancer done.")
print(df_bc)
save_dataframe(df_bc, "outputs/breast_cancer_logistic.csv")

df_mnist = run_mnist_mlp_experiment(
    bits_list=(1, 2, 3, 4, 5),
    hidden_units=128,
    seed=0,
    subset_train=20000,
    subset_test=5000,
)
print("MNIST done.")
print(df_mnist)
save_dataframe(df_mnist, "outputs/mnist_mlp.csv")

print("All real-data experiments finished.")
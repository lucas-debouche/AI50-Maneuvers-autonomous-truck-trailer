import pandas as pd

def load_demo(demo_path):
    demo = pd.read_csv(demo_path)
    obs_columns = [col for col in demo.columns if col.startswith("obs_")]
    X, y = demo[obs_columns].values, demo["action_steer"].values
    return X, y

if __name__ == "__main__":
    X, y = load_demo("../../../demonstrations.csv")
    print(X.shape, y.shape)
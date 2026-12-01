import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from scipy.stats import norm
from scipy.optimize import minimize
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.cluster.vq import kmeans, vq
import warnings
import subprocess
import scipy as sp
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Используется устройство: {device}")


LATENT_DIM = 4

class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 16, 4, stride=2, padding=1),
            nn.GroupNorm(4, 16), nn.ReLU())
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32), nn.ReLU())
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, 4, stride=2, padding=1),
            nn.GroupNorm(8, 64), nn.ReLU())
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 32, 256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.flatten(x)
        x = torch.relu(self.fc(x))
        return self.fc_mu(x), self.fc_logvar(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, 64 * 32), nn.ReLU())
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32), nn.ReLU())
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1),
            nn.GroupNorm(4, 16), nn.ReLU())
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose1d(16, 1, 4, stride=2, padding=1),
            nn.Sigmoid())

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 64, 32)
        x = self.deconv1(x)
        x = self.deconv2(x)
        x = self.deconv3(x)
        return x


class Classifier(nn.Module):
    def __init__(self, latent_dim, n_types):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, n_types))
    def forward(self, z):
        return self.net(z)


class VAE(nn.Module):
    def __init__(self, latent_dim, n_types=3):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.classifier = Classifier(latent_dim, n_types)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        logits = self.classifier(z)
        ret_dict = {
            "mu": mu,
            "logvar": logvar,
            "image": recon,      # renamed from recon for consistency with old code
            "class": logits
        }
        return ret_dict


@torch.no_grad()
def latent_to_real(z, model):
    model_device = next(model.parameters()).device
    z = torch.as_tensor(z, dtype=torch.float32, device=model_device).reshape(1, -1)
    # 1D decoder output: (batch, channel, length) = (1, 1, 256).
    probabilities = model.decoder(z)[0, 0].cpu().numpy()
    length = 100
    num_seq = 3
    old_idx = np.linspace(0, 1, len(probabilities))
    new_idx = np.linspace(0, 1, length)
    y = np.interp(new_idx, old_idx, probabilities)
    sequences = []
    for i in range(num_seq):
        mask = np.random.uniform(0, 1, length)
        sequences.append("".join("A" if p > r else "B" for p, r in zip(y, mask)))
    return sequences


def re_minmax_(value, border):
    return value * (border[1] - border[0]) + border[0]

def load_initial_data(file_path):
    df = pd.read_csv(file_path, float_precision="round_trip")
    coord_cols = sorted(
        (col for col in df.columns if col.startswith('x_')),
        key=lambda col: int(col.split('_')[1]),
    )
    df = df.groupby(coord_cols, as_index=False)['gyr'].mean()
    X = df[coord_cols].values
    y = df['gyr'].values
    return X, y

EI_XI = 0.01
# 3. Вычисление Expected Improvement (EI)
def expected_improvement(model, X, X_sample, xi=EI_XI):
    # calculate mean and stdev via surrogate function
    mu, sigma = model.predict(X_sample, return_std=True)
    # start prediction using surrogate model
    mu_sample = model.predict(X)
    # find the best score
    mu_sample_opt = max(mu_sample)
    imp = mu - mu_sample_opt - xi
    # При нулевой дисперсии улучшение уже известно, делить на sigma не нужно.
    ei = np.maximum(imp, 0.0)
    mask = sigma > 0
    Z = imp[mask] / sigma[mask]
    # calculate the expectation of improvement
    ei[mask] = imp[mask] * sp.stats.norm.cdf(Z) + sigma[mask] * sp.stats.norm.pdf(Z)
    return ei, mu, sigma

LATENT_BOUNDS = (-3, 3)

def optimize(X_init, y_init): # X_data, Y_data - данные с моделирования
    # Инициализация гауссовского процесса
    kernel = 1.0 * Matern(nu=2.5)
    gpr = GaussianProcessRegressor(kernel=kernel, random_state=0,n_restarts_optimizer=50)
    gpr.fit(X_init, y_init)
    #Начало подбора точки#
    sample_size = 1000
    x_sample = np.random.uniform(
        *LATENT_BOUNDS,
        size=(sample_size, LATENT_DIM)
    )
    ei, mu, std = expected_improvement(model=gpr, X=X_init, X_sample=x_sample, xi=EI_XI)
    x_next = x_sample[np.argmax(ei)]
    return x_next

def suggest_coords(path):
    # Загрузка начальных данных из файла
    # Для пустого файла выбираем начальную точку нужной размерности.
    with open(path, 'r') as f:
        content = f.read()
        if not content:  # или if len(content) == 0
            print("data file is empty")
            point = np.random.uniform(*LATENT_BOUNDS, size=LATENT_DIM)
            return point
    file_path = path
    X_init, y_init = load_initial_data(file_path)
    next_point = optimize(X_init, y_init)
    return next_point


def ger_file(seq, save_path):
    file_str = "#N31m5n6\n\n"
    file_str += f"100 atoms\n99 bonds\n\n"
    file_str += "Coords\n\n"
    for i in range(len(seq)):
        file_str += f"{i+1} {i+1} {i+1} 0\n"
    file_str +="\nTypes\n\n"
    for i in range(len(seq)):
        c = 1
        if seq[i] == "B":
            c = 2
        file_str += f"{i+1} {c}\n"
    file_str += "\nBonds\n\n"
    for i in range(len(seq)-1):
        file_str += f"{i+1} 1 {i+1} {i+2}\n"
    file = open(save_path + "/poly.ml", 'w')
    file.write(file_str)
    file.close()

def run_vmd(seq, coords, index):
    path = f"test_{index}"
    os.makedirs(path, exist_ok=True)
    os.system("cp in.abp.run " + path)
    os.system("cp solv.ml " + path)
    ger_file(seq, path)
    #os.system("mpirun -np 8 /opt/lammps/lmp_ubuntu_24Dec20_kokkos_cuda_cmake -sf gpu -in in.amphdiblock &")
    result = subprocess.run(["mpirun", "-n", "8",os.path.expanduser("~/buglakov/lammps/lammps-23Jun2022/build_active3d_vel/lmp"),"-in","in.abp.run"],cwd=path,capture_output=True,text=True,check=True)
    print(f"VMD command output: {result.stdout}")
    print(f"VMD command errors (if any): {result.stderr}")
    log_name = f"log.{index}.txt"
    os.system(f"cp {path}/log.35_25_40.txt output/log/{log_name}")
    trj_name = f"trj_{index}.lammpstrj"
    os.system(f"cp {path}/log_fileT.lammpstrj output/trj/{trj_name}")
    gyr_name = f"gyration_{index}.txt"
    os.system(f"cp {path}/gyration.txt output/gyr/{gyr_name}")

def output_to_dat(coords,seq, out_file, index):
    path = f"test_{index}"
    df = pd.read_csv(path+'/gyration.txt', sep=r'\s+', comment='#', header=None, names=['step', 'gyr'])
    new_elem = {f'x_{j}': value for j, value in enumerate(coords)}
    gyration = df.iloc[-6:-1, 1].to_numpy()
    mean_gyr = np.mean(gyration)
    std_gyr = np.std(gyration)
    print(f"Расчёт {index}: mean gyration = {mean_gyr}, std gyration = {std_gyr}")
    new_elem.update({"gyr": -mean_gyr, "seq": seq})
    if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
        temp = pd.read_csv(out_file, float_precision="round_trip")
    else:
        temp = pd.DataFrame(columns=list(new_elem))
    temp.loc[len(temp)] = new_elem
    temp.to_csv(out_file, index=False)
    return mean_gyr



def main():
    global LATENT_DIM
    
    #Загрузка модели#
    path = "models/model_lat_4/"
    state_dict = torch.load(path + "best_model.pt", map_location="cpu")
    LATENT_DIM = state_dict["encoder.fc_mu.weight"].shape[0]
    num_classes = state_dict["classifier.net.2.weight"].shape[0]
    model = VAE(latent_dim=LATENT_DIM, n_types=num_classes).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    #Создание структуры#
    os.makedirs("output", exist_ok=True)
    os.makedirs("output/log", exist_ok=True)
    os.makedirs("output/trj", exist_ok=True)
    os.makedirs("output/gyr", exist_ok=True)
    #Начало оптимизации #

    path = "data_opt.csv"#путь до данных
    # Создаёт пустой файл (0 байт)
    open(path, "w").close()

    for iteration in range(50):  # main cycle
        cords = suggest_coords(path)  # предложение координаты
        print(f"SUGGESTED CORDS: {cords}")
        seqs = latent_to_real(cords, model)  # восстановление последовательности из координаты
        gyrations = []
        for i, seq in enumerate(seqs):
            index = iteration * len(seqs) + i
            run_vmd(seq, cords, index)
            gyrations.append(output_to_dat(cords,seq, path, index))
        print(f"Итерация {iteration + 1}: mean gyration = {np.mean(gyrations)}, std по репликам = {np.std(gyrations)}")


if __name__ == "__main__":
    main()

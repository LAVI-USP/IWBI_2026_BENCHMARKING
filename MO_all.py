from Victre.ModelObserver import CHO, NPW, PWMF
import json
import numpy as np
import cv2
import matplotlib.pyplot as plt
import random
from sklearn.metrics import roc_curve, auc

np.random.seed(42)
random.seed(42)
n_readers = 10  # number of random iterations for training and testing
training_ratio = 1  # by default testing ratio is 1 - training_ratio
results_folder = "results"  # change this to the VICTRE results folder
Tau = 41.83825544430513


"""
def get_performance(MO, testing_present, testing_absent, LKE=True, function="sum"):
    
    Calcula performance (ROC, AUC, d') de um Model Observer.

    Parâmetros:
    - run_function: função que executa o MO (equivalente ao self.run)
    - testing_present: lista de imagens com sinal
    - testing_absent: lista de imagens sem sinal
    - LKE: tarefa Location Known Exactly
    - function: "sum" ou "max" (para search task)

    Retorna:
    - dict com fpr, tpr, auc, dP
    

    # Rodar MO
    scores_present = MO.run(testing_present, LKE=LKE, function=function)[2]
    scores_absent = MO.run(testing_absent, LKE=LKE, function=function)[2]

    # Concatenar scores e labels
    scores = np.concatenate([scores_present, scores_absent])
    truth = np.concatenate([
        np.ones(len(scores_present)),
        np.zeros(len(scores_absent))
    ])

    # ROC
    fpr, tpr, _ = roc_curve(truth, scores)

    # d'
    dP = (np.mean(scores_present) - np.mean(scores_absent)) / np.sqrt(
        0.5 * np.var(scores_present) + 0.5 * np.var(scores_absent)
    )

    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc(fpr, tpr),
        "dP": dP
    } , 
"""
modality = "dm"
statistics = {}
scores = {}


def get_performance(
    MO,
    testing_present,
    testing_absent,
    threshold = 0,
    LKE=True,
    function="sum",
    internal_noise_std=0.0,   # 🔥 novo parâmetro
    normalize_scores=True     # 🔥 novo parâmetro
):
    """
    Calcula performance (ROC, AUC, d') de um Model Observer.

    Parâmetros:
    - MO: objeto com método .run()
    - testing_present: lista de imagens com sinal
    - testing_absent: lista de imagens sem sinal
    - LKE: tarefa Location Known Exactly
    - function: "sum" ou "max"
    - internal_noise_std: desvio padrão do ruído interno (gaussiano)
    - normalize_scores: aplica z-score nos scores finais

    Retorna:
    - dict com fpr, tpr, auc, dP
    """

    # =========================
    # 1. Rodar MO
    # =========================
    scores_present = MO.run(testing_present, LKE=LKE, function=function)[2]
    scores_absent = MO.run(testing_absent, LKE=LKE, function=function)[2]

    scores_present = np.array(scores_present, dtype=np.float64)
    scores_absent = np.array(scores_absent, dtype=np.float64)

    # =========================
    # 2. Normalização (z-score) 🔥
    # =========================
    if normalize_scores:
        all_scores = np.concatenate([scores_present, scores_absent])
        mean = np.mean(all_scores)
        std = np.std(all_scores)

        # evitar divisão por zero
        if std > 0:
            scores_present = (scores_present - mean) / std + 1e-8
            scores_absent = (scores_absent - mean) / std + 1e-8

    # =========================
    # 3. Internal Noise 🔥
    # =========================
    
    #noise_present = np.random.normal(0, internal_noise_std, size=scores_present.shape)
    #noise_absent = np.random.normal(0, internal_noise_std, size=scores_absent.shape)

    scores_present = scores_present + internal_noise_std
    scores_absent = scores_absent + internal_noise_std

    # =========================
    # 4. ROC
    # =========================
    scores = np.concatenate([scores_present, scores_absent])
    truth = np.concatenate([
        np.ones(len(scores_present)),
        np.zeros(len(scores_absent))
    ])

    fpr, tpr, _ = roc_curve(truth, scores)

    # =========================
    # 5. d' (robusto)
    # =========================
    var_p = np.var(scores_present)
    var_a = np.var(scores_absent)

    pooled_std = np.sqrt(0.5 * var_p + 0.5 * var_a)

    if pooled_std > 0:
        dP = (np.mean(scores_present) - np.mean(scores_absent)) / pooled_std + 1e-8
    else:
        dP = 0.0  # evita NaN

    #Calcula a taxa de verdadeiros positivos
    VP = np.sum(scores_present >= threshold)/len(scores_present)


    # =========================
    # 6. Retorno
    # =========================
    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc(fpr, tpr),
        "dP": dP,
        "Vp": VP
    }

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

# select the model we want to use

#MO = NPW(results_folder=None,
#         modality=modality,
#         training_ratio=training_ratio,
#         signal_present_samples=signal_present,
#         signal_absent_samples=signal_absent,
#         )

#MO = PWMF(results_folder=None,
#        modality=modality,
#        training_ratio=training_ratio,
#        signal_present_samples=signal_present,
#        signal_absent_samples=signal_absent,
#        )

#Creates the lists containing the images

THRESHOLD = 150
#INTERNAL_NOISE = 150
#INTERNAL_NOISE = 30
INTERNAL_NOISE = noise_present = np.random.normal(0, 15, size=(50))


signal_present = []
signal_absent  = []

for i in range(0,100):
    img_present = np.load(f'/home/dyego/Desktop/IWBI_2026_Code/vct-denoising/ROI_{i}.npy')
    img_present = img_present.astype(np.float32)
    img_present = img_present[520-64:520+64,490-64:490+64]
    #img_present = (img_present - np.mean(img_present))/(np.std(img_present))
    img_present = (img_present - np.min(img_present))/(np.max(img_present) - np.min(img_present))
    img_absent = np.load(f'/home/dyego/Desktop/IWBI_2026_Code/vct-denoising/ROI_{i}_smc.npy')
    img_absent = img_absent.astype(np.float32)
    img_absent = img_absent[520-64:520+64,490-64:490+64]
    #img_absent = (img_absent- np.mean(img_absent))/(np.std(img_absent))
    img_absent = (img_absent- np.min(img_absent))/(np.max(img_absent) - np.min(img_absent))

    signal_present.append(img_present)
    signal_absent.append(img_absent)



#signal_present_train = signal_present
#signal_absent_train = signal_absent

#ignal_present_test = signal_present
#signal_absent_test = signal_absent

signal_present_train = signal_present[:50]
signal_absent_train = signal_absent[:50]

signal_present_test = signal_present[50:]
signal_absent_test = signal_absent[50:]


MO = CHO(channel_type="LGauss",
        signal_present_samples=signal_present_train,
        signal_absent_samples=signal_absent_train,
        channel_params={
            "LGauss_N": 3,
            "LGauss_A": 2,
            "LGauss_B": 2
        },
        results_folder=None,
        modality=modality,
        training_ratio=training_ratio,
        channel_filter="convolutional")

print("Resultados da Imagem GT")
results_gt = get_performance(MO, signal_present_test, signal_absent_test,threshold = THRESHOLD, LKE=True, function="sum",internal_noise_std=INTERNAL_NOISE,normalize_scores=False)

print(results_gt)

scores_present_gt = MO.run(signal_present_test, LKE=True, function="sum")[2]
scores_absent_gt = MO.run(signal_absent_test, LKE=True, function="sum")[2]

print("########SCORES PRESENT########")
print(scores_present_gt)
print("########SCORES ABSENT########")
print(scores_absent_gt)

all_results = {}
def convert(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.float32, np.float64)):
            return float(o)
        return o

    # ----- SALVAR RESULTADOS -----
all_results[f"realization_{0}"] = {
    "performance": {k: convert(v) for k, v in results_gt.items()},
    "scores_present": convert(scores_present_gt),
    "scores_absent": convert(scores_absent_gt)
}
# ----- SALVAR JSON -----
with open("results/gt.json", "w") as f:
    json.dump(all_results, f, indent=4)


def run_experiment(MO, threshold, internal_noise, path_present, path_absent, output_path):
    """
    path_present e path_absent devem ser strings com placeholders:
    exemplo:
    path_present = "/.../ROI_{i}_PG_100dose_rlz{rlz}.npy"
    path_absent  = "/.../ROI_{i}_smc_PG_100dose_rlz{rlz}.npy"
    """

    doses = [100,50,25]
    for dose in doses:
        all_results = {}
        for rlz in range(5):
            signal_present = []
            signal_absent  = []

            for i in range(100):
                # ----- LOAD PRESENT -----
                img_present = np.load(
                    path_present.format(i=i, rlz=rlz,dose = dose)
                ).astype(np.float32)
                img_present = (img_present- Tau*(1-dose/100))/(dose/100)
                img_present = img_present[520-64:520+64, 490-64:490+64]
                #img_present = (img_present - np.mean(img_present)) / (np.std(img_present) + 1e-10)
                img_present = (img_present - np.min(img_present))/(np.max(img_present) - np.min(img_present))
                # ----- LOAD ABSENT -----
                img_absent = np.load(
                    path_absent.format(i=i, rlz=rlz,dose = dose)
                ).astype(np.float32)
                img_absent = (img_absent- Tau*(1-dose/100))/(dose/100)
                img_absent = img_absent[520-64:520+64, 490-64:490+64]
                #img_absent = (img_absent - np.mean(img_absent)) / (np.std(img_absent) + 1e-10)
                img_absent = (img_absent- np.min(img_absent))/(np.max(img_absent) - np.min(img_absent))

                signal_present.append(img_present)
                signal_absent.append(img_absent)
            
            signal_present = signal_present[50:]
            signal_absent = signal_absent[50:]

            # ----- PERFORMANCE -----
            results = get_performance(
                MO,
                signal_present,
                signal_absent,
                threshold=threshold,
                LKE=True,
                function="sum",
                internal_noise_std=internal_noise,
                normalize_scores=False
            )

            # ----- SCORES -----
            scores_present = MO.run(signal_present, LKE=True, function="sum")[2]
            scores_absent  = MO.run(signal_absent,  LKE=True, function="sum")[2]

            # ----- CONVERTER PARA JSON -----
            def convert(o):
                if isinstance(o, np.ndarray):
                    return o.tolist()
                if isinstance(o, (np.float32, np.float64)):
                    return float(o)
                return o

            all_results[f"realization_{rlz}"] = {
                "performance": {k: convert(v) for k, v in results.items()},
                "scores_present": convert(scores_present),
                "scores_absent": convert(scores_absent)
            }

        # ----- SALVAR JSON -----
        with open(output_path.format(dose = dose), "w") as f:
            json.dump(all_results, f, indent=4)

#Rodando para a imagem Ruidosa 
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/vct-denoising/ROI_{i}_PG_{dose}dose_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/vct-denoising/ROI_{i}_smc_PG_{dose}dose_rlz{rlz}.npy',
'results/noisy{dose}.json')


#Rodando para a imagem filtrada BM3D
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGBM3D/ROI_{i}_PG_{dose}_dose_denoised_bmd3d_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGBM3D/ROI_{i}_smc_PG_{dose}_dose_denoised_bmd3d_rlz{rlz}.npy',
'results/bm3d{dose}.json')


#Rodando para a imagem filtrada DNCNN 
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGDNCNN/ROI_{i}_PG_{dose}_dose_denoised_dncnn_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGDNCNN/ROI_{i}_smc_PG_{dose}_dose_denoised_dncnn_rlz{rlz}.npy',
'results/dncnn{dose}.json')

#Rodando para a imagem filtrada DRUnet
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGDRUNET/ROI_{i}_PG_{dose}_dose_denoised_drunet_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGDRUNET/ROI_{i}_smc_PG_{dose}_dose_denoised_drunet_rlz{rlz}.npy',
'results/drunet{dose}.json')

#Rodando para a imagem filtrada DSccp 
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGDSCCP/ROI_{i}_PG_{dose}_dose_denoised_dsccp_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGDSCCP/ROI_{i}_smc_PG_{dose}_dose_denoised_dsccp_rlz{rlz}.npy',
'results/dsccp{dose}.json')

#Rodando para a imagem filtrada GSDRunet 
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGGSDRUNET/ROI_{i}_PG_{dose}_dose_denoised_gsdrunet_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGGSDRUNET/ROI_{i}_smc_PG_{dose}_dose_denoised_gsdrunet_rlz{rlz}.npy',
'results/gsdrunet{dose}.json')

#Rodando para a imagem filtrada Restormer
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGRESTORMER/ROI_{i}_PG_{dose}_dose_denoised_restormer_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGRESTORMER/ROI_{i}_smc_PG_{dose}_dose_denoised_restormer_rlz{rlz}.npy',
'results/restormer{dose}.json')

#Rodando para a imagem filtrada SCUnet
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGSCUNET/ROI_{i}_PG_{dose}_dose_denoised_scunet_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGSCUNET/ROI_{i}_smc_PG_{dose}_dose_denoised_scunet_rlz{rlz}.npy',
'results/scunet{dose}.json')


#Rodando para a imagem filtrada SwinIR
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGSWINIR/ROI_{i}_PG_{dose}_dose_denoised_swinir_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGSWINIR/ROI_{i}_smc_PG_{dose}_dose_denoised_swinir_rlz{rlz}.npy',
'results/swinir{dose}.json')

###-- Resultados para a pipeline --##
#Rodando para a imagem filtrada BM3D Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineBM3D/ROI_{i}_PG_{dose}_dose_denoised_pipeline_bmd3d_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineBM3D/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_bmd3d_rlz{rlz}.npy',
'results/bm3d{dose}_pipeline.json')


#Rodando para a imagem filtrada DNCNN Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineDNCNN/ROI_{i}_PG_{dose}_dose_denoised_pipeline_dncnn_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineDNCNN/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_dncnn_rlz{rlz}.npy',
'results/dncnn{dose}_pipeline.json')

#Rodando para a imagem filtrada DRUnet Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineDRUNET/ROI_{i}_PG_{dose}_dose_denoised_pipeline_drunet_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineDRUNET/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_drunet_rlz{rlz}.npy',
'results/drunet{dose}_pipeline.json')

#Rodando para a imagem filtrada DSccp Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineDSCCP/ROI_{i}_PG_{dose}_dose_denoised_pipeline_dsccp_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineDSCCP/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_dsccp_rlz{rlz}.npy',
'results/dsccp{dose}_pipeline.json')

#Rodando para a imagem filtrada GSDRunet Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineGSDRUNET/ROI_{i}_PG_{dose}_dose_denoised_pipeline_gsdrunet_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineGSDRUNET/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_gsdrunet_rlz{rlz}.npy',
'results/gsdrunet{dose}_pipeline.json')

#Rodando para a imagem filtrada Restormer Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineRESTORMER/ROI_{i}_PG_{dose}_dose_denoised_pipeline_restormer_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineRESTORMER/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_restormer_rlz{rlz}.npy',
'results/restormer{dose}_pipeline.json')

#Rodando para a imagem filtrada SCUnet Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineSCUNET/ROI_{i}_PG_{dose}_dose_denoised_pipeline_scunet_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineSCUNET/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_scunet_rlz{rlz}.npy',
'results/scunet{dose}_pipeline.json')


#Rodando para a imagem filtrada SwinIR Pipeline
run_experiment(MO, THRESHOLD, INTERNAL_NOISE,
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineSWINIR/ROI_{i}_PG_{dose}_dose_denoised_pipeline_swinir_rlz{rlz}.npy',
'/home/dyego/Desktop/IWBI_2026_Code/OutputDenoisePGPipelineSWINIR/ROI_{i}_smc_PG_{dose}_dose_denoised_pipeline_swinir_rlz{rlz}.npy',
'results/swinir{dose}_pipeline.json')
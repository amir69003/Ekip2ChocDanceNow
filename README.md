# 🕺 Everybody Dance Now — Interface Graphique

**Projet réalisé par :**  
- **Joubrane BELABBAS BENGRAA**  
- **Amir BENZIANE**

Ce projet propose une interface graphique interactive permettant d’explorer différentes approches de transfert de mouvement et de style en danse, à partir de vidéos et de squelettes humains.  
Il combine des méthodes sans apprentissage, des réseaux neuronaux profonds et des GANs pour générer des animations réalistes.

---

## 🎥 Vidéo de démonstration

👉 **Tutoriel YouTube** :  
https://youtu.be/6b8lZFWuQeA

---

## 🖥️ Fonctionnalités de l’interface

### 1️⃣ VideoSkeleton — Extraction du squelette

Ce module permet d’extraire automatiquement les **squelettes humains** à partir d’une vidéo grâce à **MediaPipe**.

- **Extraction** : génération des coordonnées des articulations image par image  
- **Paramétrage** : réglage du `mod_frame` (échantillonnage temporel)  
- **Rôle** : étape de **prétraitement indispensable** pour alimenter les modèles de Deep Learning

---

### 2️⃣ Nearest Neighbor — Imitation par voisin le plus proche

Approche **baseline sans apprentissage**.

- **Principe** :  
  Pour chaque pose d’une vidéo **SOURCE**, on cherche la pose la plus proche (distance euclidienne) dans une base **TARGET**
- **Sortie** :  
  affichage direct de l’image correspondante

👉 Sert de **référence minimale** pour comparer les méthodes apprenantes.

---

## 🧠 Architectures & Choix Techniques

### 3️⃣ Vanilla Neural Network — Skeleton → Image (Ske → Im)

Cette approche apprend à reconstruire le corps du danseur à partir d’un **vecteur de pose**.

#### Architecture — `GenNNSke26ToImage`

- **Entrée** :  
  vecteur plat de dimension **26** (13 articulations principales en 2D)
- **Structure** :  
  Multi-Layer Perceptron (MLP) profond  
  - 2 couches cachées de **1500 neurones**
- **Activations** :  
  - ReLU (couches internes)  
  - Tanh (sortie image)

📌 **Justification** :  
Passer d’un vecteur extrêmement compact (26 valeurs) à une image haute résolution nécessite une forte capacité de mémorisation, d’où la largeur importante des couches.

---

### 4️⃣ Vanilla Neural Network — Image + Skeleton → Image (Im → Im)

Le squelette est d’abord **rendu sous forme d’image**, puis transformé en image réaliste via un réseau **Encoder–Decoder**.

#### Architecture — `GenNNSkeImToImage`

- **Encoder** :
  - 4 blocs de convolutions descendantes
  - LeakyReLU + InstanceNorm
- **Bottleneck** :
  - **Self-Attention spatiale** pour capturer les relations globales entre les membres
- **Decoder** :
  - 4 blocs de convolutions transposées

#### Choix de conception spécifiques

- **SEBlocks (Squeeze-and-Excitation)**  
  - Mécanisme d'attention peu coûteux
  - Intégrés dans chaque étape du décodeur  
  - Coût computationnel faible  
  - Amélioration notable de la **qualité des textures**

- **Blocs Résiduels (Residual Blocks)**  
  - Stabilisent l’apprentissage  
  - Préservent la structure du squelette  
  - Facilitent la convergence (évite la disparition du gradient)

#### Résolution 256 × 256

- En **64 × 64**, le squelette est trop grossier (aliasing, ambiguïtés)
- En **256 × 256**, les articulations sont clairement distinguables
- Apprentissage plus lent mais qualité visuelle meilleure

---

### 5️⃣ GAN — Generative Adversarial Network

Cette partie vise à **pousser le réalisme visuel** via un entraînement adversarial.

- **Implémentation** : `src/GenGAN.py`
- **Principe** :
  - Générateur : produit des images réalistes à partir du squelette
  - Discriminateur : distingue images réelles et générées
- **Perceptual Loss (VGG19)** :
  - Calculée sur plusieurs couches
  - Force le respect des **concepts visuels globaux** (bras, jambes, visage)
  - Complète les pertes pixel-wise (L1)

👉 Résultat : images **plus nettes**, **plus cohérentes** et visuellement crédibles.

---


## ⚙️ Technologies utilisées

- **Python 3.10**
- **PyQt6** — Interface graphique
- **PyTorch** — Deep Learning
- **OpenCV** — Traitement vidéo
- **MediaPipe** - Squelette
- **NumPy / PIL**
- **Apple MPS / CUDA / CPU** (auto-détection)

---

## 🚀 Lancement de l’application

### 1️⃣ Créer un environnement Python 3.10

Vérifiez que Python 3.10 est bien installé :

    python3.10 --version

Créez ensuite un environnement virtuel à la racine du projet :

    python3.10 -m venv venv

---

### 2️⃣ Activer l’environnement virtuel

Sous Linux / macOS :

    source venv/bin/activate

Sous Windows (PowerShell) **(Non testé !)**:

    venv\Scripts\Activate.ps1

Une fois activé, le terminal doit afficher `(venv)` au début de la ligne.

---

### 3️⃣ Installer les dépendances

Mettez à jour pip puis installez les dépendances du projet :

    pip install --upgrade pip
    pip install -r requirements.txt

---

### 4️⃣ Lancer l’application graphique

Une fois l’environnement prêt et les dépendances installées, lancez l’interface graphique :

    python main_gui.py

L’interface graphique **Everybody Dance Now** s’ouvre alors automatiquement. (cf. Vidéo de démo pour le tutoriel)



# PERS-RECO — Variabilité des décisions d'un LLM selon la persona médicale

Projet de groupe (3 étudiants, Master 2 IA, cours LLM). Rendu avant le **13 décembre 2026** : code + rapport (format ECAI, LaTeX) + vidéo.

## Objectif scientifique

Mesurer à quel point la décision d'un LLM « médecin » (hospitaliser ou non un patient) varie selon la persona qu'on lui donne dans le prompt.

**Priorité de recherche : la variabilité entre personas.**

**Sous-objectif : la performance des personas**, évaluée de deux façons :
- chaque persona **isolée** ;
- les personas combinées en **vote majoritaire**.

## Choix déjà validés (ne pas les remettre en cause sans demander)

- **Un seul LLM : MedGemma.** Un second modèle uniquement s'il reste du temps.
- **Données : vignettes issues de NHAMCS**, échantillon cible d'environ **2000 vignettes** si c'est raisonnable.
- **Personas construites à partir de la littérature uniquement** (pas de validation par des médecins).
- **24 personas** :
  - 18 en plan factoriel : expérience (junior / senior) × spécialité (urgentiste / généraliste / santé publique) × objectif (sécurité / coûts / neutre) ;
  - 1 persona neutre (contrôle) ;
  - 5 personas aléatoires (contrôle).
- **Démo interactive réelle, hébergée en ligne** (Space Hugging Face ; page statique depuis le 2 déc 2026, car un Space Gradio exige un abonnement PRO, Gradio gardé pour la démo locale).
- **Calcul** : Google Colab ou ordinateur portable personnel (Lenovo Legion Pro, GPU local).

## Structure du dépôt (à adapter si besoin)

```
.
├── CLAUDE.md
├── requirements.txt          # dépendances figées, identiques en local et sur Colab
├── config/
│   ├── personas.yaml         # définition des 24 personas + sources bibliographiques
│   └── experiment.yaml       # modèle, température, nb de vignettes, graine, chemins
├── data/                     # données brutes et vignettes (ne pas committer les gros fichiers)
├── src/
│   ├── data.py               # chargement NHAMCS, construction des vignettes
│   ├── personas.py           # génération des prompts à partir de personas.yaml
│   ├── inference.py          # boucle MedGemma, cache, reprise après crash
│   ├── parsing.py            # extraction de la décision depuis la sortie du modèle
│   └── analysis.py           # métriques de variabilité, figures, tableaux
├── tests/
├── results/                  # sorties brutes JSONL + figures + tableaux (régénérables)
├── demo/                     # app Gradio
└── report/                   # sources LaTeX, figures incluses depuis results/
```

## Commandes

À compléter au fur et à mesure que les scripts existent :

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # torch CUDA (GPU)
pip install -r requirements.txt
hf auth login                                 # accès MedGemma (licence acceptée sur Hugging Face)
pytest                                        # tests unitaires
python -m src.parsing --in results/smoke      # re-parser un run sans relancer le modèle
python -m src.data --config config/experiment.yaml   # vignettes -> data/vignettes.jsonl (+ compte rendu, relecture)
python -m src.personas --config config/experiment.yaml   # 24 personas vérifiées -> results/personas_preview.md
python -m src.inference --n 20 --out results/smoke   # test rapide sur petit échantillon
python -m src.inference --out results/full           # run complet (inference.n_vignettes_run = 400, ~23 h)
python -m src.inference --config config/experiment_gemma3.yaml --out results/full_gemma3   # second modèle, ~20 min
python -m src.inference --config config/experiment_qwen3.yaml --out results/full_qwen3     # troisième modèle, ~17 min
python -m src.inference --config config/experiment_llama32.yaml --out results/full_llama32   # Llama 3.2 3B, ~11 min
python -m src.inference --config config/experiment_qwen3_8b.yaml --out results/full_qwen3_8b  # Qwen3 8B en 8 bits, ~54 min
python -m src.analysis                               # effets + variabilité des personas, 5 modèles (analysis.runs) -> <run>/analysis/ + results/analysis/ (~30 s)
python -m src.analysis --in results/full             # un seul run
python -m demo.export --config config/demo.yaml      # données de la démo -> demo/data/demo_data.json (non committé)
python demo/app.py                                   # démo locale Gradio (version en ligne : demo/static/, publication : demo/README.md)
```

## Conventions de code

- Python 3, typage et docstrings courtes. Code lisible avant code malin.
- **Reproductibilité** : graine fixée dans `config/experiment.yaml`, jamais en dur dans le code. Les prompts exacts et les paramètres de génération sont enregistrés avec chaque résultat.
- **Aucune valeur en dur** (chemins, nombre de vignettes, hyperparamètres) : tout passe par `config/`.
- **Inférence robuste** : écrire les résultats au fil de l'eau (JSONL), pouvoir reprendre là où on s'est arrêté, car les sessions Colab coupent.
- **Sorties du modèle** : demander un format strict (JSON), et gérer explicitement les sorties mal formées (les compter, ne jamais les ignorer en silence).
- Les résultats et figures du rapport doivent pouvoir être **régénérés par une commande** depuis `results/`.

## Façon de travailler avec Claude Code

- **Toujours proposer un plan avant de coder** et attendre la validation.
- **Une tâche à la fois**, petite et vérifiable. Tester sur un petit échantillon (par ex. 20 vignettes × quelques personas) avant tout run complet.
- Ne jamais lancer le run complet (2000 × 24) sans demande explicite.
- Ne pas modifier `config/personas.yaml` ni les choix scientifiques ci-dessus sans demander : ce sont des décisions du groupe.
- Ne jamais inventer de chiffre, de référence bibliographique ou de nom de colonne NHAMCS : si une information manque, le dire.
- Après chaque étape qui fonctionne, proposer un commit avec un message clair.
- Branche par personne ; ne pas committer sur `main` directement.

## Équipe et organisation

- 3 personnes, au moins 2 h par jour chacune ; bon niveau LaTeX ; débutants en montage vidéo.
- **Répartition des rôles : proposition à valider** (A, B, C = les trois membres, à nommer) :
  - A : données, vignettes et analyse ;
  - B : personas, inférence et parsing ;
  - C : démo, rapport et vidéo.
  Chacun relit le travail d'un autre.

## Plan et état d'avancement

Dates proposées, à ajuster. À mettre à jour à chaque session (cocher, dater, noter les blocages).

- [ ] **0. Cadrage** (27–28 nov) : trancher les « points à préciser », valider les rôles, environnement installé pour les trois
- [x] **1. Données** (28 nov – 1 déc) : NHAMCS, variables, vignettes, échantillon d'environ 2000 cas, vérification manuelle sur une dizaine
  - 27 nov : `src/data.py` + tests ; 2000 vignettes (1000/1000) générées. Libellés CIM-10-CM : fichier CDC `icd10cm_order_2022.txt` à placer dans `data/raw/icd10cm/` (URL dans `config/experiment.yaml`). Relecture manuelle des 10 vignettes de `data/manual_check.md` : validée (27 nov). PR : nicolasdapzol/IA_LLM_PERSMED#1. Limite : 123 libellés RFV sont tronqués (« ... ») dans le fichier Stata comme dans les formats SAS officiels.
- [ ] **2. Personas** (28 nov – 2 déc, en parallèle de 1) : sources, 18 factorielles + 1 neutre + 5 aléatoires, génération des prompts
  - 27 nov : blocs validés (`report/personas_blocks_draft.md`), inscrits dans `config/personas.yaml` ; `src/personas.py` + tests ; identités non médicales tirées (graine 42) : police officer, auctioneer, accountant, scientist, collector. Reste : vérification des 12 références par le groupe (champ `verified_by`, liste dans `report/personas_sources_candidates.md`).
- [ ] **3. Inférence et parsing** (2–5 déc) : MedGemma, reprise sur crash, sortie JSON stricte, test de fumée sur 20 vignettes ; mesurer le temps par appel
  - 27 nov : `src/inference.py`, `src/parsing.py` + tests. MedGemma 1.5 raisonne avant de répondre (`<unused94>thought … <unused95>`). Deux modes dans la config (`--mode`). Tests de fumée 20 × 24 : `no_thinking` (raisonnement vide pré-rempli) 0,107 s/appel, 0 invalide, mais 1,9 % d'hospitalisation (désaccord moyen 0,019) ; `thinking` 8,5 s/appel (~114 h pour 2000 × 24), 1 sortie tronquée sur 480, 74 % d'hospitalisation (désaccord moyen 0,158). Décision du groupe : mode `thinking`, 400 vignettes (voir « Décisions sur l'inférence »).
  - 27 nov, accélération (2 vignettes × 24, mode thinking) : lots de 16 ou 24 plus lents (mémoire GPU saturée) ; vLLM 0.34 (env. séparé `.venv-vllm`, cache KV limité à ~15 k tokens sur 12 Go) 3,5 s/appel contre 8,2 s, mais **non reproductible** (deux runs identiques : 40/48 décisions égales, 0 texte identique). transformers à lots fixes : **reproductible** (48/48 textes identiques). Mais changer la taille des lots change 17 à 27 % des décisions (arrondis bf16 sur ~900 tokens de raisonnement) : un « bruit numérique » à mesurer et comparer à l'effet des personas.
- [ ] **4. Run complet** (5–8 déc) : 400 × 24 = 9 600 appels (~23 h), en local avec transformers, lots de 8 ; puis mesure du bruit numérique
  - 29 nov : run MedGemma terminé (`results/full`, 23,3 h de calcul, 18 sorties invalides sur 9 600 = 0,19 % : 17 raisonnements tronqués, 1 JSON invalide). Analyse provisoire : seul l'objectif joue (hospitalisation sécurité 0,81 / neutre 0,71 / coûts 0,50) ; kappa de Fleiss 0,474 ; vote majoritaire exactitude équilibrée 0,63. Reste : mesure du bruit numérique (protocole proposé, à valider).
  - 29 nov : second modèle **Gemma 3 4B** (`config/experiment_gemma3.yaml`, réponse directe sans raisonnement, lots de 24) : test de fumée 20 × 24 puis run 400 × 24 (`results/full_gemma3`, ~20 min, 0 sortie invalide). Analyse provisoire : objectif plus marqué (sécurité 0,86 / neutre 0,75 / coûts 0,31) ; kappa 0,350 ; sans persona médicale (N00, R01–R05) ~91 % d'hospitalisation ; vote majoritaire exactitude équilibrée 0,68. Accord avec MedGemma sur un même couple (vignette, persona) : 0,771. Limite : MedGemma raisonne (~860 tokens), Gemma 3 non.
  - 29 nov : troisième modèle **Qwen3 4B sans raisonnement** (`config/experiment_qwen3.yaml`, bloc `<think></think>` vide pré-rempli = `enable_thinking=False` ; options `model.loader: causal_lm` et `model.content_format: string` ajoutées à `src/inference.py`) : run 400 × 24 (`results/full_qwen3`, 17 min, 9 600 sorties JSON strictes, 0 invalide). Analyse provisoire : objectif très marqué (sécurité 0,88 / neutre 0,49 / coûts 0,09) ; kappa 0,329 ; N00 0,53 ; vote majoritaire exactitude équilibrée 0,75 (meilleur des trois). Accord avec MedGemma 0,708, avec Gemma 3 0,744.
  - 29 nov : **bruit numérique de Gemma 3 et Qwen3** (option `--batch-size`, relance des 9 600 appels en lots de 8 au lieu de 24 : `results/noise_gemma3_b8`, `results/noise_qwen3_b8`, ~30 et ~21 min). Décisions changées : Gemma 3 37/9 600 (0,39 %), Qwen3 56/9 600 (0,58 %), presque toutes sur des cas où le score de référence était incertain (p entre 0,1 et 0,9). Désaccord entre deux personas ne différant que d'un facteur, rapporté au bruit : objectif ×97 / ×90, spécialité ×17 / ×9, expérience ×5 / ×3,5 (Gemma 3 / Qwen3). Taux par facteur et vote majoritaire inchangés à ±0,01. MedGemma (mode raisonnement) reste à mesurer.
  - 29 nov : **bruit numérique de MedGemma** (relance de N00, `F_junior_urgentiste_securite`, `F_junior_urgentiste_couts` × 400, lots de 8 mais autres voisins : `results/noise_medgemma_b8`, ~3 h, 3 raisonnements tronqués). **142/1 196 décisions changées (11,9 %)**, 10 à 16 % selon la persona, dont 140 avec un score de référence quasi certain (p > 0,99 ou < 0,01) : le score final ne mesure pas la stabilité de la décision (elle dépend de tout le raisonnement). Taux d'hospitalisation stables (|Δ| ≤ 0,035) ; désaccord sécurité/coûts 0,346 → 0,345. Désaccord entre deux personas ne différant que d'un facteur, rapporté au bruit : objectif ×2,2, spécialité ×1,5, expérience ×1,3. Conséquence : chez MedGemma, une grande part du désaccord par vignette est du bruit ; seuls l'effet moyen de l'objectif et les taux agrégés sont robustes. À prendre en compte pour fixer les formules de l'étape 5.
  - 29 nov : **quatrième et cinquième modèles**, réponse directe sans raisonnement, runs 400 × 24, 9 600 sorties JSON strictes et 0 invalide chacun. **Llama 3.2 3B Instruct** (`config/experiment_llama32.yaml`, date du gabarit figée par `model.chat_template_kwargs`, sinon la date du jour entre dans le prompt ; `results/full_llama32`, 11 min) : hospitalisation 0,40 (sécurité 0,77 / neutre 0,16 / coûts 0,04) ; N00 0,56 ; désaccord moyen 0,295 ; kappa 0,240 ; vote majoritaire exactitude équilibrée 0,69. **Qwen3 8B quantifié en 8 bits** (`config/experiment_qwen3_8b.yaml`, option `model.quantization: 8bit`, bitsandbytes ; 16,4 Go en bf16 ne tiennent pas sur 12 Go ; lots de 8 car en lots de 24 la mémoire GPU monte à 11,7 Go et WSL a redémarré deux fois ; `results/full_qwen3_8b`, 54 min) : hospitalisation 0,68 (0,87 / 0,70 / 0,47) ; N00 0,66 ; désaccord 0,138 ; kappa 0,556 (le moins sensible aux personas) ; vote exactitude équilibrée 0,69. Limites : bitsandbytes calcule en fp16 ; bruit numérique mesuré le 30 nov (voir ci-dessous).
  - 30 nov : **bruit numérique de Llama 3.2 3B et Qwen3 8B** (relance des 9 600 appels avec une autre taille de lot : Llama 24 → 8, `results/noise_llama32_b8`, 15 min ; Qwen3 8B 8 → 4, `results/noise_qwen3_8b_b4`, 91 min ; 0 invalide). Llama : 87/9 600 décisions changées (0,91 %), toutes sur des scores incertains ; rapport au bruit objectif ×54, spécialité ×5,3, expérience ×6,0. **Qwen3 8B : 408/9 600 (4,25 %)**, dont 142 avec un score de référence hors de [0,1 ; 0,9] et 960 appels dont le score bouge de plus de 0,1 ; rapport au bruit objectif ×6,4, spécialité ×2,0, expérience ×1,2. Taux agrégés stables (|Δ| ≤ 0,009) ; vote majoritaire 0,685 → 0,677. Hypothèse non vérifiée : la quantification LLM.int8 traite à part les activations extrêmes détectées sur tout le lot, donc la composition du lot change le calcul. Comme chez MedGemma, seuls l'effet moyen de l'objectif et les taux agrégés sont robustes pour Qwen3 8B.
- [ ] **5. Analyse** (8–10 déc) : variabilité entre personas (priorité), performance de chaque persona isolée, puis en vote majoritaire ; figures régénérables
  - 30 nov : `src/analysis.py` + tests (méthode validée par Nicolas). **Effet moyen = différence de taux d'hospitalisation (points) entre deux groupes de personas**, vignette par vignette : chaque niveau d'objectif, de spécialité et d'expérience contre sa référence (neutre, généraliste, junior, dans `analysis.reference_levels`), persona médicale sans objectif − N00, non médicale − N00, médicale sans objectif − non médicale. Calculé sur toutes les vignettes, les cas positifs, les cas négatifs et en exactitude équilibrée ; IC 95 % par bootstrap des vignettes stratifié par classe (2000 tirages) ; modèle linéaire à effets fixes vignette (erreurs groupées) + test de Wald des interactions ; η² ; effets recalculés sur la relance de bruit numérique quand elle a les 24 personas. Résultats : l'objectif domine partout (η² 0,08 MedGemma à 0,46 Llama ; vignette 0,22 à 0,53 ; résidu vignette × persona 0,30 à 0,43) ; spécialité et expérience η² ≤ 0,007 ; interactions significatives sauf chez MedGemma, mais petites (η² ≤ 0,006). Identité de médecin sans objectif : −40 points chez Llama, −16 chez Gemma 3. Variabilité et performance : voir les deux points suivants.
  - 30 nov : **plan d'analyse validé** (A = variabilité, B = performance). Choix : vote sur les personas valides ; votes sur des sous-ensembles hors du rapport ; distribution du nombre de personas minoritaires par vignette (pas d'analyse par caractéristiques de vignette) ; figures du rapport : taux par persona, paires contre bruit, sensibilité / spécificité.
  - 30 nov : **partie A codée** (`src/variability.py` + tests, appelée par `python -m src.analysis`) : désaccord par vignette et distribution du nombre de personas minoritaires, kappa de Fleiss (24, 18 factorielles, contrôles, chaque objectif), désaccord par type de paire rapporté au bruit, taux par persona et écart aux contrôles. Sorties : `<run>/analysis/variability.md` + CSV, `results/analysis/variability_all_models.md`, `persona_rates.png`, `pairs_vs_noise.png`, `disagreement_distribution.png`, `pairwise_disagreement.png`. Désaccord moyen (24 personas) : MedGemma 0,162, Gemma 3 0,184, Qwen3 4B 0,231, Llama 0,295, Qwen3 8B 0,138. À objectif fixé, l'accord est fort sauf chez MedGemma (kappa 0,63 à 0,90 contre 0,55 à 0,59). Pics de la distribution : 6 personas minoritaires chez Gemma 3 et Qwen3 4B (les 6 « coûts » votent en bloc), 12 chez Llama (vignettes coupées en deux).
  - 30 nov : **partie B codée** (`src/performance.py` + tests, même commande ; ~28 s pour les 5 modèles, surtout le bootstrap des AUC) : sensibilité, spécificité, exactitude équilibrée (EE) et AUC (score continu p(hospitalize)) de chaque persona ; vote majoritaire sur les personas valides (égalité → hospitaliser), AUC de p, écarts appariés au vote ; mêmes mesures sur les relances de bruit. Sorties : `<run>/analysis/performance.md`, `performance_personas.csv`, `performance.json`, `results/analysis/performance_all_models.md`, `sens_spec.png`. `scripts/synthese_metrics.py` supprimé (remplacé). Vote EE : MedGemma 0,630, Gemma 3 0,675, Qwen3 4B 0,748, Llama 0,688, Qwen3 8B 0,685 ; égalités 15 / 6 / 4 / 91 / 12. Le vote bat la persona moyenne (+0,2 à +8,5 points) mais pas la meilleure persona choisie a posteriori. AUC des personas peu dispersée (écart max − min de 0,03 à 0,12) alors que l'EE varie de 0,52 à 0,75 : **l'objectif déplace surtout le seuil de décision, pas la capacité à distinguer les cas** (personas alignées sur une même courbe ROC dans `sens_spec.png`). Limites : scores MedGemma extrêmes à 100 % (AUC ≈ EE) ; la décision et le score (≥ 0,5) divergent sur 0 à 254 appels selon le modèle (Llama 254). Bruit : EE du vote stable (|Δ| ≤ 0,008), EE d'une persona |Δ| ≤ 3,2 points.
- [ ] **6. Démo** (5–10 déc, en parallèle de 4–5) : Gradio, Space Hugging Face
  - 2 déc : **choix du groupe** : résultats précalculés seulement (aucun modèle appelé en direct : MedGemma avec raisonnement prendrait des minutes par appel sur un Space gratuit), sous-ensemble de vignettes publié sur le Space (pas les 400), interface en anglais. `demo/export.py` (lit les runs de `analysis.runs`, vérifie que chaque prompt enregistré est identique au prompt reconstruit, choisit par classe les 10 vignettes au plus fort désaccord moyen + 10 au hasard, graine de `experiment.yaml` ; réglages dans `config/demo.yaml`) et `demo/app.py` (autonome : gradio + pandas + JSON) + `tests/test_demo.py`. Onglets : patient (grille 18 + 6 contrôles, vote vs décision réelle, 5 modèles côte à côte, prompt exact et raisonnement de MedGemma), résultats sur toutes les vignettes (tableau des modèles, taux par persona), méthode et limites. Testé seulement sur des données factices : reste à lancer l'export sur les vrais résultats, relire, puis créer le Space (commandes dans `demo/README.md`).
  - 2 déc : **démo en ligne** : https://huggingface.co/spaces/NicolasHugg/pers-reco (page : https://nicolashugg-pers-reco.static.hf.space/). Export sur les vrais résultats : 40 vignettes × 24 personas × 5 modèles (4,5 Mo). Hugging Face refuse désormais un Space Gradio sans abonnement PRO (erreur 402) ; choix de Nicolas : **Space statique gratuit**, avec `demo/static/index.html` (HTML/JS sans dépendance, même contenu et mêmes onglets que `demo/app.py`, cliquer une case de la grille ouvre l'appel correspondant). Testée avec jsdom sur les vraies données (4 800 vues, 0 erreur, cases conformes aux données). Reste : relecture dans un navigateur, mobile compris, et relecture des contenus par le groupe.
- [ ] **7. Rapport** (1–12 déc, au fil de l'eau) : squelette LaTeX dès le début
- [ ] **8. Vidéo** (9–12 déc) : script, enregistrement, montage
- [ ] **9. Livraison** (12 déc, marge d'un jour avant le 13) : relecture croisée, tout se régénère depuis le dépôt

Dépendances : 1 et 2 sont indépendantes ; 3 a besoin des deux (code démarrable avec des données provisoires) ; 5 dépend des décisions de l'étape 0 (métrique, vérité terrain, règle du vote).

## Décisions de cadrage (27 nov 2026)

- **Décision du LLM : binaire**, hospitaliser / ne pas hospitaliser.
- **Vérité terrain : la décision réelle enregistrée dans NHAMCS.**
- **Vote majoritaire : sur les 24 personas.** En cas d'égalité (12–12), on retient « hospitaliser » (décision prudente). Compter et rapporter le nombre d'égalités.
- **Variabilité entre personas, mesurée par** :
  - le désaccord par vignette ;
  - l'accord global entre personas ;
  - l'écart de chaque persona aux contrôles (persona neutre et 5 aléatoires) ;
  - le taux d'hospitalisation par persona (et l'effet de chaque facteur : expérience, spécialité, objectif).
  Les formules exactes restent à fixer avant l'étape 5.

## Données NHAMCS (décidé le 27 nov 2026)

- **Source : NHAMCS, fichier des urgences (ED), année 2022** (dernière année de la survey). Fichier `ed2022.zip` et documentation `doc22-ed-508.pdf`, sur le FTP du CDC (`https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHAMCS/`). Fichiers SAS et Stata ; à convertir en CSV avec Python. Ne pas committer les données.
- **Variables retenues pour les vignettes** (noms issus de la documentation 2022, **à vérifier sur le fichier réel avant de coder**) :
  - patient : `AGE`, `SEX` ;
  - constantes initiales : `TEMPF`, `PULSE`, `RESPR`, `BPSYS`, `BPDIAS`, `POPCT` ;
  - motif de consultation : `RFV1` à `RFV5` ;
  - blessures : `INJPOISAD`, `INJURY72`, `INTENT15`, `INJURY_ENC`, `CAUSE1` ;
  - maladies chroniques : `ASTHMA`, `CANCER`, `CHF`, `CAD`, `COPD`, `CKD`, `ESRD`, `HTN`, `DIABTYP0/1/2`, `DEPRN`, `OBESITY`, `HYPLIPID`, `ALZHD`, `CEBVD`, `ETOHAB`, `SUBSTAB`, `EDHIV`, `OSA`, `OSTPRSIS`, `HPE` ;
  - diagnostics du médecin : `DIAG1` à `DIAG5` (et `PRDIAG1` à `PRDIAG5` si utile) ;
  - examens : variables de services diagnostiques (biologie, `EKG`, tests, imagerie).
- **Colonnes vérifiées sur le fichier réel (27 nov 2026, `df.columns`, 913 colonnes)** : toutes les variables retenues ci-dessus existent sous ces noms exacts. Le fichier contient aussi : `INJURY`, `CAUSE2`, `CAUSE3` (blessures), `RFV13D`, `RFV23D`, `RFV33D`, `RFV43D`, `RFV53D` (variantes des motifs de consultation ; **à examiner dans la documentation avant de choisir entre `RFV1`–`RFV5` et ces colonnes**), `TOTCHRON`, `NOCHRON`, `EPISODE`, `IMMEDR`, `PAINSCALE` (non retenues pour l'instant).
- **Variables exclues des vignettes** : tout ce qui révèle l'issue ou l'hospitalisation (`ADMIT`, `ADMTPHYS`, `LOS`, `HDDIAG*`, `HDSTAT`, `ADISP`, `OBSSTAY`, `STAY24`, `BOARDED`, `LOV`) et les variables d'issue de la visite (`NODISP`, `NOFU`, `RETRNED`, `RETREFFU`, `OBSDIS`, `TRANNH` et toutes les colonnes d'issue listées plus haut), ainsi que `NUMGIV`, `NUMDIS`, `GPMED1` à `GPMED30` (médicaments donnés ou prescrits), les gestes, médicaments, intervenants et variables du service (non retenus par le groupe).
- **Choix assumé à justifier dans le rapport** : les diagnostics du médecin et les examens sont enregistrés pendant ou à la fin de la visite ; les inclure rend la tâche plus facile que celle d'un médecin au moment de la décision. Le dire explicitement dans les limites.
- **Définition de la décision réelle (vérité terrain)** : « hospitalisation » = `ADMITHOS` **ou** `OBSHOS` (observation puis hospitalisation) **ou** transfert vers un autre hôpital (`TRANOTH`, `TRANPSYC`) (confirmé par le groupe). `TRANNH` (retour ou transfert en maison de retraite) n'est pas un transfert au sens de cette définition. Les issues ambiguës sont exclues (voir « Décisions complémentaires »).
- Conditions d'usage du fichier : usage statistique uniquement, pas de ré-identification, pas de croisement avec d'autres données identifiables ; les poids (`PATWT`) sont nécessaires pour des estimations nationales (à mentionner dans le rapport).

## Décisions complémentaires (27 nov 2026)

- **Issues ambiguës : exclues du jeu de vignettes** (`LWBS`, `LBTC`, `LEFTAMA`, `DOA`, `DIEDED`, `OTHDISP`, et valeurs manquantes sur les variables d'issue). Compter et rapporter le nombre de visites exclues.
- **Tirage : échantillon stratifié 50/50**, soit environ 1000 vignettes « hospitalisation » et 1000 « non hospitalisation » (graine dans `config/experiment.yaml`, poids non utilisés). Conséquences à écrire dans le rapport : la prévalence de l'échantillon n'est pas celle de la réalité ; la référence naïve est 50 % ; utiliser des métriques adaptées (sensibilité, spécificité, exactitude équilibrée) plutôt que la seule exactitude.
- **Désaccord par vignette** (métrique de variabilité principale) : pour une vignette, soit `p` la proportion des 24 personas qui répondent « hospitaliser » ; **désaccord = min(p, 1 − p)** (proportion de personas hors de la majorité, entre 0 et 0,5). L'accord global (kappa de Fleiss), l'écart aux contrôles et le taux d'hospitalisation par persona restent des mesures complémentaires.

## Décisions sur les personas (27 nov 2026)

- **Construction par blocs** : une persona factorielle = phrase « expérience » + phrase « spécialité » + phrase « objectif ». Deux personas voisines ne diffèrent que d'un bloc. 8 blocs à rédiger et sourcer (2 + 3 + 3).
- **Contrôle neutre = aucune persona** : le prompt contient seulement la consigne commune et la vignette.
- **5 personas aléatoires = identités non médicales** (par exemple enseignant, cuisinier), pour mesurer l'effet d'une persona sans compétence médicale.
- **Sortie du modèle : décision seule**, en JSON (`hospitalize` / `do_not_hospitalize`), sans justification.
- **Langue : anglais**, comme les vignettes.
- **Sources** : Claude propose des références candidates (avec lien ou DOI et passage justificatif) ; le groupe vérifie chacune avant de l'inscrire dans `config/personas.yaml`.

## Décisions sur l'inférence (27 nov 2026)

- **Modèle : `google/medgemma-1.5-4b-it`** (accès soumis à licence sur Hugging Face ; révision exacte figée dans la config).
- **Décodage glouton** (`do_sample=False`), un appel par couple (vignette, persona) : la variabilité mesurée vient des personas, pas du hasard.
- **Score continu enregistré** : probabilité de « hospitalize » face à « do_not_hospitalize » au moment de la décision.
- **Sorties invalides** : pas de nouvel essai ; comptées comme manquantes et rapportées (par persona).
- **Test de fumée : 20 vignettes (10/10) × 24 personas** = 480 appels, avant tout run complet.
- **Mode avec raisonnement** (`generation.mode: thinking`, décidé le 27 nov 2026) : sans raisonnement, le modèle n'hospitalise presque jamais (1,9 %).
- **Run complet : 400 vignettes (200/200) × 24 personas** (`inference.n_vignettes_run`), car 2000 × 24 prendrait ~114 h. Le fichier des 2000 vignettes reste inchangé ; on prend les 200 premières de chaque classe dans l'ordre du fichier (déjà tiré au hasard).
- **Backend : transformers, lots de 8 fixes** (reproductible : 48/48 textes identiques en relançant). vLLM écarté : 2,4× plus rapide mais non reproductible.
- **Bruit numérique à mesurer** : changer la taille des lots change 17 à 27 % des décisions (arrondis bf16 sur ~900 tokens de raisonnement). Relancer une partie des appels (par ex. N00 + 2 personas, 400 vignettes) avec une autre taille de lot et comparer ce bruit au désaccord entre personas ; à rapporter dans le rapport. Protocole exact à fixer avant l'étape 5.

## Consignes du cours (source : `report/consignes.md`, résumé)

**Partie 1 : vidéo de démonstration (5 minutes)**
- **Sans aucun son** : tout passe par des animations, des sous-titres ou des mises en évidence visuelles.
- **Publique** (par exemple sur YouTube), avec le lien déposé sur TOMUSS.
- Elle commence par : nom du projet, date, nom du cours, noms des étudiants.
- Structure libre ; pour un prototype : introduction, but, fonctionnalités principales (avantages, innovations), développement (architecture, techniques, technologies), démonstration.

**Partie 2 : code et rapport**
- Rapport au **format ECAI 2025, piste « démonstration »** (gabarit LaTeX sur le site de l'appel à contributions ECAI 2025). Conseil de l'enseignant : regarder les actes ECAI 2025 pour la structure et le contenu.
- Rédigé sur **Overleaf**, avec l'enseignant invité sur le projet (adresse dans `report/consignes.md`).
- **3 pages maximum + 1 page de références au plus.**
- Dépôt sur **TOMUSS** d'**un seul ZIP** : PDF du rapport + code source, avant la date limite. Le rapport doit contenir les **liens vers le code à jour et vers la vidéo**.
- Pour toute question : contacter directement l'enseignant coordinateur.

Conséquences pour le projet : la démo interactive en ligne est au centre du rapport et de la vidéo ; le rapport est très court (3 pages), donc résultats et figures choisis avec soin ; la vidéo se prépare comme des diapositives animées sous-titrées.

## Points à préciser (ne pas deviner)

- Règles sur l'usage d'outils d'IA : **non précisées** dans `report/consignes.md` ; à demander à l'enseignant si nécessaire.
- Date et heure exactes de la limite de dépôt sur TOMUSS (le 13 décembre 2026 est la date retenue par le groupe).

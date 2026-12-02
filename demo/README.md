---
title: PERS-RECO
emoji: 🩺
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Does a persona change an AI doctor's hospitalization decision?
---

# PERS-RECO — interactive demo

Same emergency-department case, 24 personas in the prompt, 5 open language models:
see when the decision to hospitalize changes. All outputs were computed in advance
(greedy decoding); no model runs in this demo. Research demo, not medical advice.

Data: vignettes written from the NHAMCS 2022 emergency-department public-use file (CDC/NCHS),
a subset of the vignettes used in the experiment.

<!--
Notes pour le groupe (en français ; ce fichier sert aussi de carte au Space).

Ce dossier est la racine du Space. app.py est autonome : gradio + pandas + data/demo_data.json.

1. Exporter les données (en local, là où se trouvent results/ et data/) :
       python -m demo.export --config config/demo.yaml
   -> demo/data/demo_data.json (ignoré par git : ne pas le committer).
2. Tester en local :
       python demo/app.py            # http://127.0.0.1:7860
3. Créer le Space (une fois) et y pousser le dossier :
       hf auth login
       hf repos create <compte>/pers-reco --type space --space-sdk gradio
       hf upload <compte>/pers-reco demo . --repo-type space --exclude "export.py" "__pycache__/*"
   Relancer la commande upload après chaque nouvel export.
-->

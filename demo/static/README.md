---
title: PERS-RECO
emoji: 🩺
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
pinned: false
short_description: Does a persona change an AI doctor's decision?
---

# PERS-RECO — interactive demo

Same emergency-department case, 24 personas in the prompt, 5 open language models:
see when the decision to hospitalize changes. All outputs were computed in advance
(greedy decoding); no model runs in this demo. Research demo, not medical advice.

Data: vignettes written from the NHAMCS 2022 emergency-department public-use file (CDC/NCHS),
a subset of the vignettes used in the experiment.

<!--
Notes pour le groupe (en français ; ce fichier sert de carte au Space statique).
Ce dossier (demo/static/) est la racine du Space ; demo_data.json y est ajouté à l'envoi
(voir demo/README.md). La page index.html est autonome : aucune dépendance externe.
-->

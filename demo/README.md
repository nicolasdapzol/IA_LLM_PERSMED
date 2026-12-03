# PERS-RECO — démo

Démo en ligne : https://huggingface.co/spaces/NicolasHugg/pers-reco
(page directe : https://nicolashugg-pers-reco.static.hf.space/)

Résultats précalculés seulement : aucun modèle n'est appelé (décision du groupe, 2 déc 2026).

- `export.py` : lit les runs (`analysis.runs`) et écrit `data/demo_data.json` (ignoré par git).
- `static/` : **version en ligne**, page HTML/JS autonome (`index.html`, sans dépendance) et carte
  du Space (`README.md`, `sdk: static`). C'est la racine du Space.
- `app.py` : version Gradio, même contenu, pour la démo locale.

**Pourquoi une page statique** (2 déc 2026) : Hugging Face exige désormais un abonnement PRO pour
héberger un Space Gradio, même sur le CPU gratuit (erreur 402). Les Spaces statiques restent
gratuits. Comme la démo ne lit que des résultats précalculés, une page statique suffit.

## Commandes

1. Exporter les données (en local, là où se trouvent `results/` et `data/`) :

       python -m demo.export --config config/demo.yaml

2. Tester en local, au choix :

       python demo/app.py                                     # Gradio, http://127.0.0.1:7860
       cp demo/data/demo_data.json demo/static/ && python -m http.server -d demo/static 8000
       # puis http://127.0.0.1:8000 ; supprimer demo/static/demo_data.json ensuite (ne pas le committer)

3. Publier sur le Space (jeton Hugging Face avec droit d'écriture : `hf auth login`) :

       hf repos create <compte>/pers-reco --type space --space-sdk static --public   # une seule fois
       hf upload <compte>/pers-reco demo/static . --repo-type space
       hf upload <compte>/pers-reco demo/data/demo_data.json demo_data.json --repo-type space

   Relancer les commandes `upload` après chaque nouvel export ou modification de la page.

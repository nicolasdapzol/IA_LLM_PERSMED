# Script de la vidéo PERS-RECO (5 min, sans son)

Brouillon à valider par le groupe (rôle C). Contraintes du cours (`report/consignes.md`) :
**5 minutes, aucun son**, tout passe par du texte, des animations et des mises en évidence ;
la vidéo **commence par** le nom du projet, la date, le nom du cours et les noms des étudiants ;
publique (YouTube), lien déposé sur TOMUSS et inscrit dans le rapport.

Choix proposés (à valider) :
- **Textes à l'écran en anglais**, comme le rapport ECAI, les vignettes et la démo. Faciles à traduire si le groupe préfère le français.
- **Rythme de lecture** : au plus ~2 lignes courtes à la fois, chaque texte visible au moins 3 s (≈ 15 caractères/s). Le texte ci-dessous est volontairement court : ne pas en ajouter sans retirer autre chose.
- **Format** : diapositives animées (PowerPoint, Google Slides ou Canva, export vidéo) + une capture d'écran de la démo (OBS Studio), montées ensemble. Aucune musique.
- Tous les chiffres viennent des analyses du dépôt (`CLAUDE.md`, `results/analysis/`). **À revérifier sur les sorties finales** avant l'enregistrement.

À compléter avant de tourner : `[NOM 1]`, `[NOM 2]`, `[NOM 3]`, `[NOM DU COURS]`, `[DATE]`, `[URL SPACE]`, `[URL DÉPÔT]`, et toute la scène 7 (la démo n'existe pas encore).

---

## Vue d'ensemble

| # | Scène | Début | Durée |
|---|-------|-------|-------|
| 1 | Titre | 0:00 | 15 s |
| 2 | Question de départ | 0:15 | 25 s |
| 3 | But | 0:40 | 20 s |
| 4 | Données : de NHAMCS à la vignette | 1:00 | 30 s |
| 5 | Les 24 personas | 1:30 | 35 s |
| 6 | Architecture | 2:05 | 40 s |
| 7 | Démo | 2:45 | 65 s |
| 8 | Résultats | 3:50 | 50 s |
| 9 | Limites et message à retenir | 4:40 | 12 s |
| 10 | Liens et fin | 4:52 | 8 s |
| | **Total** | | **5:00** |

---

## Scène 1 — Titre (0:00–0:15)

**Visuel** : fond uni, titre au centre, apparition en fondu ligne par ligne.

**Texte à l'écran** :
> **PERS-RECO**
> Does a persona change an AI doctor's decision?
>
> [NOM DU COURS] — Master 2 IA
> [NOM 1] · [NOM 2] · [NOM 3]
> [DATE]

---

## Scène 2 — Question de départ (0:15–0:40)

**Visuel** : un même dossier patient (icône) au centre ; trois bulles « You are… » arrivent l'une après l'autre ; sous chacune, une décision différente apparaît (vert / rouge).

**Textes successifs** :
1. « Same patient. Same AI model. » (0:15–0:21)
2. Bulles : « You are a senior emergency physician… » / « …focused on patient safety » / « …focused on reducing costs » (0:21–0:31)
3. Décisions sous les bulles : **HOSPITALIZE** / **HOSPITALIZE** / **DO NOT HOSPITALIZE** (0:31–0:35)
4. « Does the persona in the prompt change the decision? » (0:35–0:40)

*Exemple illustratif ; remplacer si possible par un vrai cas tiré de `results/full` (même vignette, décisions différentes selon l'objectif).*

---

## Scène 3 — But (0:40–1:00)

**Visuel** : deux cartes qui apparaissent, la première plus grande (priorité).

**Texte** :
> **Main goal:** measure how much decisions vary across personas
> **Secondary goal:** how good is each persona — alone, and in a majority vote?

Petite ligne en bas : « Task: hospitalize or not? — binary decision »

---

## Scène 4 — Données (1:00–1:30)

**Visuel** : animation en trois temps, de gauche à droite.
1. Logo / nom « NHAMCS 2022 — US emergency department visits (CDC) » (1:00–1:08)
2. Une ligne de tableau (colonnes AGE, SEX, PULSE, RFV1, DIAG1…) qui se transforme en paragraphe de texte (la vignette ; prendre un extrait réel de `data/vignettes.jsonl`, une phrase suffit) (1:08–1:20)
3. Compteur : « 2,000 vignettes, 50 % admitted / 50 % not » puis « 400 used per model (200 / 200) » (1:20–1:30)

**Mise en évidence** : à l'étape 2, barrer en rouge les colonnes d'issue (« ADMIT, LOS… removed: no outcome leak »).

**Texte de bas d'écran** : « Ground truth = real decision recorded in NHAMCS »

---

## Scène 5 — Les 24 personas (1:30–2:05)

**Visuel** : construction d'une grille, bloc par bloc.
1. Trois colonnes de blocs qui tombent : **Experience** (junior / senior) × **Specialty** (emergency / general practice / public health) × **Objective** (safety / costs / neutral) (1:30–1:42)
2. Les blocs s'assemblent en phrase : « You are a **junior** **emergency physician**… **your priority is patient safety**. » (1:42–1:50)
3. Grille 2 × 3 × 3 = **18 factorial personas** (1:50–1:56)
4. + **1 neutral control** (no persona) + **5 non-medical controls** (police officer, auctioneer, accountant, scientist, collector) → **24** (1:56–2:05)

**Ligne en bas** : « Persona blocks built from the medical literature »

---

## Scène 6 — Architecture (2:05–2:45)

**Visuel** : schéma de flux qui s'allume étape par étape (flèches animées).

```
Vignette ─┐
          ├─> Prompt ─> LLM (greedy) ─> strict JSON ─> Parser ─> JSONL ─> Analysis ─> Figures
Persona  ─┘                                   │
                                     p(hospitalize) score
```

**Textes successifs** :
1. « 400 vignettes × 24 personas = 9,600 calls per model » (2:05–2:13)
2. « Main model: MedGemma 1.5 4B (reasons before answering) » (2:13–2:20)
3. « + 4 models: Gemma 3 4B, Qwen3 4B, Llama 3.2 3B, Qwen3 8B » (2:20–2:26)
4. « Greedy decoding · strict JSON output · invalid outputs counted, never hidden » (2:26–2:33)
5. « Results written as we go → resume after a crash · ~23 h for MedGemma on one laptop GPU » (2:33–2:39)
6. « Python · Hugging Face transformers · Gradio » (logos) (2:39–2:45)

---

## Scène 7 — Démo (2:45–3:50)

> ⚠️ **À réécrire quand la démo existe** (étape 6 non commencée). Ce découpage suppose une app Gradio où l'on choisit une vignette et des personas, puis on voit les décisions et le vote. À adapter aux fonctionnalités réelles, et préciser à l'écran si les décisions sont calculées en direct ou lues dans les résultats.

**Visuel** : capture d'écran de la démo en ligne ([URL SPACE] visible dans la barre d'adresse au début), curseur visible, zooms sur les zones importantes.

| Temps | Action à filmer | Texte superposé |
|-------|-----------------|-----------------|
| 2:45–2:52 | Ouverture du Space | « Live demo — Hugging Face Space » |
| 2:52–3:05 | Choix d'une vignette ; zoom sur le texte | « 1. Pick a patient vignette » |
| 3:05–3:15 | Sélection de personas (ou des 24) | « 2. Pick personas » |
| 3:15–3:30 | Résultat : grille de 24 décisions, couleurs | « 3. Same patient, different decisions » |
| 3:30–3:40 | Encadré rouge autour des 6 personas « costs » | « Cost-focused personas disagree » |
| 3:40–3:50 | Vote majoritaire vs décision réelle | « Majority vote vs. real decision » |

Conseil : choisir une vignette « qui divise » (désaccord proche de 0,5) pour que la démo soit parlante ; garder la même tout le long.

---

## Scène 8 — Résultats (3:50–4:40)

**Visuel** : une figure par point, issue de `results/analysis/` ; un seul message par figure, écrit en gros au-dessus.

**8a. L'objectif domine (3:50–4:05)** — figure `persona_rates.png`
> « The **objective** drives the decision »
> « MedGemma admits: 81 % (safety) · 71 % (neutral) · 50 % (costs) »
> « Specialty and experience: almost no effect »

*Option, si la place le permet : « Qwen3 4B: 88 % · 49 % · 9 % ».*

**8b. Un seuil, pas une compétence (4:05–4:17)** — figure `sens_spec.png`, animer les points qui glissent sur une même courbe
> « Personas move the **threshold**, not the ability to tell cases apart »

**8c. Le vote (4:17–4:28)** — barre simple par modèle
> « Majority vote: balanced accuracy 0.63 – 0.75 »
> « Better than the average persona, not better than the best one »

**8d. Le bruit numérique (4:28–4:40)** — figure `pairs_vs_noise.png`
> « Control: rerun with a different batch size »
> « MedGemma: 11.9 % of decisions change from numerical noise alone »
> « Only average effects are robust »

---

## Scène 9 — Limites et message à retenir (4:40–4:52)

**Texte** :
> « Limits: diagnoses recorded at the end of the visit · 50/50 sample · small models »
> « **Take-away: one sentence of persona can change a medical decision.** »

---

## Scène 10 — Liens et fin (4:52–5:00)

**Texte** :
> Demo: [URL SPACE]
> Code: [URL DÉPÔT]
> [NOM 1] · [NOM 2] · [NOM 3] — [NOM DU COURS], [DATE]

---

## Liste de vérification avant export

- [ ] Durée totale ≤ 5:00, piste audio **supprimée** (pas seulement coupée).
- [ ] Noms, cours, date affichés dès les premières secondes.
- [ ] Chaque texte reste à l'écran au moins 3 s ; relecture par quelqu'un qui ne connaît pas le projet.
- [ ] Chiffres revérifiés sur les sorties finales de `python -m src.analysis`.
- [ ] Scène 7 réécrite selon la vraie démo.
- [ ] Vidéo publique sur YouTube ; lien sur TOMUSS et dans le rapport.

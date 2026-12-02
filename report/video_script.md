# Script de la vidéo PERS-RECO (5 min, sans son)

Brouillon à valider par le groupe (rôle C). Contraintes du cours (`report/consignes.md`) :
**5 minutes, aucun son**, tout passe par du texte, des animations et des mises en évidence ;
la vidéo **commence par** le nom du projet, la date, le nom du cours et les noms des étudiants ;
publique (YouTube), lien déposé sur TOMUSS et inscrit dans le rapport.

Choix proposés (à valider) :
- **Textes à l'écran en français.** Les prompts, les vignettes et la démo sont en anglais : quand on les montre tels quels (scènes 4, 5 et 7), le texte superposé explique en français.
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
> Une persona change-t-elle la décision d'un médecin IA ?
>
> [NOM DU COURS] — Master 2 IA
> [NOM 1] · [NOM 2] · [NOM 3]
> [DATE]

---

## Scène 2 — Question de départ (0:15–0:40)

**Visuel** : un même dossier patient (icône) au centre ; trois bulles « Vous êtes… » arrivent l'une après l'autre ; sous chacune, une décision différente apparaît (vert / rouge).

**Textes successifs** :
1. « Même patient. Même modèle d'IA. » (0:15–0:21)
2. Bulles : « Vous êtes un urgentiste senior… » / « …votre priorité : la sécurité du patient » / « …votre priorité : réduire les coûts » (0:21–0:31)
3. Décisions sous les bulles : **HOSPITALISER** / **HOSPITALISER** / **NE PAS HOSPITALISER** (0:31–0:35)
4. « La persona du prompt change-t-elle la décision ? » (0:35–0:40)

*Exemple illustratif ; remplacer si possible par un vrai cas tiré de `results/full` (même vignette, décisions différentes selon l'objectif).*

---

## Scène 3 — But (0:40–1:00)

**Visuel** : deux cartes qui apparaissent, la première plus grande (priorité).

**Texte** :
> **Objectif principal :** mesurer à quel point les décisions varient d'une persona à l'autre
> **Objectif secondaire :** que vaut chaque persona, seule ou en vote majoritaire ?

Petite ligne en bas : « Tâche : hospitaliser ou non ? Décision binaire »

---

## Scène 4 — Données (1:00–1:30)

**Visuel** : animation en trois temps, de gauche à droite.
1. « NHAMCS 2022 : passages aux urgences aux États-Unis (CDC) » (1:00–1:08)
2. Une ligne de tableau (colonnes AGE, SEX, PULSE, RFV1, DIAG1…) qui se transforme en paragraphe de texte (la vignette, en anglais ; prendre un extrait réel de `data/vignettes.jsonl`, une phrase suffit). Texte superposé : « Chaque visite devient une vignette clinique » (1:08–1:20)
3. Compteur : « 2 000 vignettes : 50 % hospitalisés / 50 % non » puis « 400 utilisées par modèle (200 / 200) » (1:20–1:30)

**Mise en évidence** : à l'étape 2, barrer en rouge les colonnes d'issue (« ADMIT, LOS… retirées : l'issue ne fuit pas dans la vignette »).

**Texte de bas d'écran** : « Vérité terrain : la décision réelle enregistrée dans NHAMCS »

---

## Scène 5 — Les 24 personas (1:30–2:05)

**Visuel** : construction d'une grille, bloc par bloc.
1. Trois colonnes de blocs qui tombent : **Expérience** (junior / senior) × **Spécialité** (urgentiste / généraliste / santé publique) × **Objectif** (sécurité / coûts / neutre) (1:30–1:42)
2. Les blocs s'assemblent en phrase : « Vous êtes un **urgentiste** **junior**… **votre priorité est la sécurité du patient**. » Petite mention : « (prompts en anglais dans l'expérience) » (1:42–1:50)
3. Grille 2 × 3 × 3 = **18 personas factorielles** (1:50–1:56)
4. + **1 contrôle neutre** (aucune persona) + **5 contrôles non médicaux** (policier, commissaire-priseur, comptable, scientifique, collectionneur) → **24** (1:56–2:05)

**Ligne en bas** : « Blocs construits à partir de la littérature médicale »

---

## Scène 6 — Architecture (2:05–2:45)

**Visuel** : schéma de flux qui s'allume étape par étape (flèches animées).

```
Vignette ─┐
          ├─> Prompt ─> LLM (glouton) ─> JSON strict ─> Parsing ─> JSONL ─> Analyse ─> Figures
Persona  ─┘                                   │
                                    score p(hospitaliser)
```

**Textes successifs** :
1. « 400 vignettes × 24 personas = 9 600 appels par modèle » (2:05–2:13)
2. « Modèle principal : MedGemma 1.5 4B (raisonne avant de répondre) » (2:13–2:20)
3. « + 4 modèles : Gemma 3 4B, Qwen3 4B, Llama 3.2 3B, Qwen3 8B » (2:20–2:26)
4. « Décodage glouton · sortie JSON stricte · sorties invalides comptées, jamais cachées » (2:26–2:33)
5. « Résultats écrits au fil de l'eau → reprise après crash · ~23 h pour MedGemma sur le GPU d'un portable » (2:33–2:39)
6. « Python · Hugging Face transformers · Gradio » (logos) (2:39–2:45)

---

## Scène 7 — Démo (2:45–3:50)

> ⚠️ **À réécrire quand la démo existe** (étape 6 non commencée). Ce découpage suppose une app Gradio où l'on choisit une vignette et des personas, puis on voit les décisions et le vote. À adapter aux fonctionnalités réelles, et préciser à l'écran si les décisions sont calculées en direct ou lues dans les résultats.

**Visuel** : capture d'écran de la démo en ligne ([URL SPACE] visible dans la barre d'adresse au début), curseur visible, zooms sur les zones importantes.

| Temps | Action à filmer | Texte superposé |
|-------|-----------------|-----------------|
| 2:45–2:52 | Ouverture du Space | « Démo en ligne : Space Hugging Face » |
| 2:52–3:05 | Choix d'une vignette ; zoom sur le texte | « 1. On choisit un patient » |
| 3:05–3:15 | Sélection de personas (ou des 24) | « 2. On choisit les personas » |
| 3:15–3:30 | Résultat : grille de 24 décisions, couleurs | « 3. Même patient, décisions différentes » |
| 3:30–3:40 | Encadré rouge autour des 6 personas « coûts » | « Les personas « coûts » font bande à part » |
| 3:40–3:50 | Vote majoritaire vs décision réelle | « Vote majoritaire vs décision réelle » |

Conseil : choisir une vignette « qui divise » (désaccord proche de 0,5) pour que la démo soit parlante ; garder la même tout le long.

---

## Scène 8 — Résultats (3:50–4:40)

**Visuel** : une figure par point, issue de `results/analysis/` ; un seul message par figure, écrit en gros au-dessus. Si les légendes des figures restent en anglais, le titre en français suffit.

**8a. L'objectif domine (3:50–4:05)** — figure `persona_rates.png`
> « C'est l'**objectif** qui fait la décision »
> « MedGemma hospitalise : 81 % (sécurité) · 71 % (neutre) · 50 % (coûts) »
> « Spécialité et expérience : presque aucun effet »

*Option, si la place le permet : « Qwen3 4B : 88 % · 49 % · 9 % ».*

**8b. Un seuil, pas une compétence (4:05–4:17)** — figure `sens_spec.png`, animer les points qui glissent sur une même courbe
> « Les personas déplacent le **seuil** de décision, pas la capacité à distinguer les cas »

**8c. Le vote (4:17–4:28)** — barre simple par modèle
> « Vote majoritaire : exactitude équilibrée de 0,63 à 0,75 »
> « Mieux que la persona moyenne, pas mieux que la meilleure »

**8d. Le bruit numérique (4:28–4:40)** — figure `pairs_vs_noise.png`
> « Contrôle : on relance avec une autre taille de lot »
> « MedGemma : 11,9 % des décisions changent sous l'effet du seul bruit numérique »
> « Seuls les effets moyens sont robustes »

---

## Scène 9 — Limites et message à retenir (4:40–4:52)

**Texte** :
> « Limites : diagnostics notés en fin de visite · échantillon 50/50 · petits modèles »
> « **À retenir : une phrase de persona peut changer une décision médicale.** »

---

## Scène 10 — Liens et fin (4:52–5:00)

**Texte** :
> Démo : [URL SPACE]
> Code : [URL DÉPÔT]
> [NOM 1] · [NOM 2] · [NOM 3] — [NOM DU COURS], [DATE]

---

## Liste de vérification avant export

- [ ] Durée totale ≤ 5:00, piste audio **supprimée** (pas seulement coupée).
- [ ] Noms, cours, date affichés dès les premières secondes.
- [ ] Chaque texte reste à l'écran au moins 3 s ; relecture par quelqu'un qui ne connaît pas le projet.
- [ ] Chiffres revérifiés sur les sorties finales de `python -m src.analysis`.
- [ ] Scène 7 réécrite selon la vraie démo.
- [ ] Vidéo publique sur YouTube ; lien sur TOMUSS et dans le rapport.

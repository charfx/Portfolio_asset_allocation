# Portfolio Asset Allocation — Casablanca Stock Exchange SAAD CHARIFI PORTfolio 2026 --- 2030

## Présentation

Ce projet présente une démarche de construction et d’optimisation d’un portefeuille d’actions cotées à la Bourse de Casablanca.

L’objectif principal est de construire progressivement un portefeuille orienté vers l’horizon 2030, en combinant :

- analyse fondamentale ;
- analyse quantitative ;
- diversification sectorielle ;
- contrôle du risque ;
- optimisation des pondérations.

Le projet ne cherche pas uniquement à sélectionner les actions ayant les meilleurs rendements historiques. Il cherche surtout à construire une allocation cohérente entre performance, volatilité, drawdown et exposition au marché marocain.

---

## Méthodologie

### 1. Sélection initiale des actions

Les actions ont d’abord été sélectionnées manuellement à travers un screener fondamental et quantitatif.

L’analyse fondamentale prend notamment en compte :

- la rentabilité de l’entreprise ;
- le ROE et le ROA ;
- la croissance du chiffre d’affaires et du résultat net ;
- les marges ;
- le niveau d’endettement ;
- la valorisation ;
- la qualité générale de l’entreprise.

Cette première étape permet de retenir uniquement des entreprises considérées comme suffisamment solides pour intégrer l’univers d’investissement.

---

### 2. Analyse quantitative individuelle

Chaque action est ensuite étudiée séparément selon plusieurs indicateurs :

- rendement annualisé ;
- volatilité ;
- ratio de Sharpe ;
- ratio de Sortino ;
- bêta par rapport au MASI ;
- maximum drawdown ;
- VaR et CVaR ;
- corrélation avec les autres actions ;
- performance ajustée du risque.

Cette étape permet d’identifier les actions qui peuvent sembler intéressantes fondamentalement, mais qui détériorent la qualité globale du portefeuille.

Dans la première version du projet, ADI a été exclue de l’allocation finale après avoir présenté un profil quantitatif défavorable sur la période étudiée.

---

### 3. Construction du portefeuille

Le portefeuille est construit à partir de plusieurs actions appartenant à différents secteurs de la Bourse de Casablanca.

Le MASI est utilisé comme benchmark afin d’étudier :

- la performance relative du portefeuille ;
- la sensibilité au marché ;
- le bêta ;
- le comportement du portefeuille pendant les phases de baisse.

Plusieurs répartitions manuelles ont d’abord été testées afin de comprendre l’impact des poids sur le rendement, la volatilité et le maximum drawdown.

---

### 4. Simulation Monte Carlo des pondérations

Une simulation Monte Carlo est ensuite utilisée pour tester un grand nombre de combinaisons de poids.

Dans ce projet, Monte Carlo ne sert pas à simuler de nouveaux prix ou de nouveaux rendements futurs.

Les rendements historiques restent inchangés.

La simulation modifie uniquement les pondérations attribuées à chaque action afin d’évaluer différentes allocations possibles.

Pour chaque portefeuille simulé, plusieurs métriques sont calculées :

- CAGR ;
- rendement annualisé ;
- volatilité annualisée ;
- Sharpe ;
- Sortino ;
- maximum drawdown ;
- Calmar ;
- VaR ;
- CVaR ;
- bêta par rapport au MASI.

---

### 5. Sélection d’une allocation robuste

Le portefeuille final n’est pas simplement celui qui possède le Sharpe maximal.

Une sélection multi-critères est appliquée afin de conserver uniquement les portefeuilles respectant plusieurs contraintes de rendement et de risque.

Les meilleures simulations sont ensuite regroupées, et les poids finaux sont calculés à partir de la médiane des meilleures allocations.

Cette approche permet d’éviter de retenir un seul portefeuille potentiellement trop dépendant d’un résultat historique particulier.

---

## Allocation finale actuelle

La première allocation robuste obtenue est la suivante :

| Action | Poids |
|---|---:|
| ENNAKL | 18.06 % |
| COLORADO | 20.70 % |
| CMGP | 11.98 % |
| TGCC | 9.34 % |
| HPS | 19.52 % |
| Disway | 20.41 % |

Les principales métriques historiques de cette allocation sont :

| Métrique | Résultat |
|---|---:|
| CAGR | 27.35 % |
| Volatilité annualisée | 21.38 % |
| Sharpe | 1.1212 |
| Sortino | 1.6413 |
| Maximum Drawdown | -18.11 % |
| Calmar | 1.5103 |
| VaR historique | 1.92 % |
| CVaR historique | 2.89 % |
| Bêta MASI | 0.8232 |

Ces résultats sont historiques et ne constituent pas une garantie de performance future.

---

## Vision 2030

Ce projet représente la première version de mon portefeuille d’investissement à horizon 2030.

L’objectif est de faire évoluer progressivement cette allocation à travers :

- de nouvelles analyses fondamentales ;
- l’ajout ou le retrait d’entreprises ;
- des mises à jour des données ;
- des tests hors échantillon ;
- une validation walk-forward ;
- une analyse par régime économique ;
- un contrôle plus avancé du drawdown ;
- une éventuelle gestion dynamique de l’exposition.

De nouvelles versions et améliorations seront publiées progressivement dans ce repository.

---

## Structure générale du projet

```text
source data
    ↓
nettoyage et synchronisation
    ↓
analyse quantitative des actions
    ↓
construction du portefeuille
    ↓
comparaison avec le MASI
    ↓
simulation Monte Carlo des poids
    ↓
sélection multi-critères
    ↓
allocation robuste finale
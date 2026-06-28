# Verliezen is belangrijker dan winnen

> *"Meedoen is belangrijker dan winnen"* — maar in deze poule draait het om: **verliezen is belangrijker dan winnen**.

Data-gedreven WK-voorspellingen voor [Scorito](https://www.scorito.com), met een omgekeerde twist: het model berekent eerst de **logische** uitslag, en draait die daarna om. Het team dat volgens het model zou winnen, verliest — terwijl het totaal aantal doelpunten ongeveer gelijk blijft.

## De grap

1. Poisson-model + FIFA-ranking → meest waarschijnlijke **niet-gelijke** uitslag
2. Uitslag omdraaien: `2-1` wordt `1-2`
3. Kampioen en topscorers volgen dezelfde filosofie: underdogs en anti-favorieten winnen

Voorbeeld:

| Model | Twist (Scorito) |
|-------|-----------------|
| Nederland - Duitsland: **2-1** | Nederland - Duitsland: **1-2** |

## Installatie

Dependencies worden lokaal geïnstalleerd in `.venv/` (niet in git — ~170 MB). De projectcode zelf is ~3 MB.

```bash
# Aanbevolen: uv (sneller, kleinere venv)
uv sync              # runtime
uv sync --extra dev  # + pytest/ruff voor ontwikkeling

# Of klassiek
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

`.venv/` en `output/` staan in `.gitignore`. Verwijder `.venv` om schijfruimte vrij te maken; herstel met `uv sync`.

## Snel starten

```bash
# Met lokale CSV (voorbeelddata)
python -m losing_is_more_important predict \
  --matches data/matches.example.csv \
  --rankings data/fifa_rankings.example.csv \
  --players data/players.example.csv \
  --output output/

# Valideer output
python -m losing_is_more_important validate --predictions output/predictions.csv
```

## Scorito-data ophalen

Endpoints zijn geconfigureerd in `config.yaml`:

| Data | Endpoint | Wedstrijden |
|------|----------|-------------|
| Teams | [`.../teams/event/750`](https://football.scorito.com/footballGeneric/v2.0/teams/event/750) | 48 landen |
| Poule-schema | [`.../matches/marketphase/458`](https://football.scorito.com/footballGeneric/v2.0/matches/marketphase/458) | 72 (groepsfase) |
| Volledig schema | [`.../matches/event/750`](https://football.scorito.com/footballGeneric/v2.0/matches/event/750) | 104 (+ knock-out) |
| Groepen A–L | [`.../eventrankings/750`](https://football.scorito.com/footballGeneric/v2.0/eventrankings/750) | officiële indeling |
| Spelers | [`ftm-query.../player/v1.0/301`](https://ftm-query.scorito.com/player/v1.0/301) | ~1466 spelers |

IDs in config:
- `football_event_id: 750` — WK-event
- `football_market_phase_id: 458` — poulefase (72 wedstrijden, groepen A–L)
- `ftm_game_id: 301` — spel/poule-ID

```bash
# Default game ID 301 — geen URL nodig
python -m losing_is_more_important fetch-scorito

python -m losing_is_more_important predict-from-scorito \
  --competition-url 301 \
  --rankings data/fifa_rankings.csv \
  --output output/
```

Groepen komen uit **eventrankings** (`GroupId` 1 = A, … 12 = L) — niet meer geraden via union-find.

Platform-config (`data/scorito_Config.json`):

```bash
python -m losing_is_more_important refresh-scorito-config
python -m losing_is_more_important show-scorito-config
```

Geen login vereist voor bovenstaande footballGeneric-endpoints. `ftm-query` spelers-endpoint werkt ook zonder sessie.

**Endpoints vinden:**

1. Open Scorito in Chrome → DevTools → Network → filter XHR/Fetch
2. Navigeer naar je WK-poule
3. Kopieer de URL van requests die JSON met wedstrijden teruggeven
4. Plak in `config.yaml`

### Cookies / sessie

Scorito kan login vereisen. Kopieer `.env.example` naar `.env`:

```bash
cp .env.example .env
```

Vul in:

```env
SCORITO_COOKIE=session=abc123; other=cookie
SCORITO_SESSION_HEADER=Authorization: Bearer token123
SCORITO_USER_AGENT=Mozilla/5.0 ...
SCORITO_REFERER=https://www.scorito.com/
```

Haal cookies op via DevTools → Network → request → kopieer als cURL → plak cookie-waarden.

### Scorito-commando's

```bash
# Alleen ophalen + cachen
python -m losing_is_more_important fetch-scorito \
  --competition-url "https://www.scorito.com/competition/12345/wk-poule"

# Volledige pipeline vanuit Scorito
python -m losing_is_more_important predict-from-scorito \
  --competition-url "https://www.scorito.com/competition/12345/wk-poule" \
  --rankings data/fifa_rankings.csv \
  --players data/players.csv \
  --output output/
```

Cache: `data/cache/scorito_matches.json` (TTL configureerbaar in `config.yaml`).

## Voortgang monitoren

Vergelijk voorspellingen met actuele Scorito-uitslagen (inclusief totaal aantal voorspelde vs gescoorde doelpunten):

```bash
# Poulefase
python -m losing_is_more_important evaluate \
  --predictions output/predictions.csv \
  --force-refresh

# Achtste finales
python -m losing_is_more_important evaluate-round-of-32 \
  --predictions output/round_of_32_predictions.csv \
  --force-refresh
```

Rapport bevat o.a. exacte uitslagen, winnaar-percentages, MAE en doelpuntentotalen (model / twisted / werkelijk).

## FIFA-ranking

Rankings worden **niet** automatisch van FIFA gescraped. Lever een CSV:

```csv
country,rank,points
Argentina,1,1885.55
France,2,1867.25
...
```

Teamnamen normaliseren via aliases in `config.yaml` (`Nederland` → `Netherlands`).

Optioneel verversen:

```bash
python scripts/refresh_fifa_rankings.py \
  --input nieuwe_ranking.csv \
  --output data/fifa_rankings.csv
```

Bron: [FIFA World Ranking](https://inside.fifa.com/fifa-world-ranking/men)

## Poisson-model

Per wedstrijd:

1. FIFA-punten → `lambda_home` en `lambda_away` (sterker team = hogere lambda)
2. Poisson-scorematrix 0–6 goals per team
3. Meest waarschijnlijke **niet-gelijke** uitslag kiezen
4. Uitslag omdraaien

Parameters in `config.yaml`:

```yaml
poisson:
  base_total_goals: 2.6    # gemiddeld ~2.4–2.8 per WK-wedstrijd
  strength_factor: 0.004
  max_goals: 6
```

## Waarom geen gelijkspel?

Scorito-poules vereisen een winnaar. Gelijkspel is statistisch vaak waarschijnlijk, maar nooit de eindvoorspelling — bij gelijkspel als hoogste kans wordt de beste niet-gelijke score gekozen, daarna omgedraaid.

## Kampioen

1. Groepsfase simuleren met twisted uitslagen (groepen A–L)
2. Top 2 per groep door naar knock-out
3. Knock-out-wedstrijden: opnieuw Poisson + twist (geen gelijkspel)
4. Winnaar van de finale = kampioen

Output: `output/champion_prediction.csv`

## Anti-topscorers (6 stuks)

Zelfde filosofie: spelers die **niet** logisch zijn als topscorer.

Score `anti_top_scorer_score` op basis van:

- lage `expected_goals`
- beperkte speelminuten
- geen penaltynemer
- land komt ver in twisted simulatie
- defensieve positie (GK, DF, DM)

Obvious favorieten (Mbappé, Kane, etc.) worden uitgesloten.

Spelers-CSV:

```csv
player,country,position,club,expected_minutes,expected_goals,is_penalty_taker
```

## Output

| Bestand | Doel |
|---------|------|
| `predictions.csv` | Volledige voorspelling (model + twist) |
| `predictions_scorito.csv` | Direct invoeren in Scorito (`home_team, away_team, prediction`) |
| `champion_prediction.csv` | Kampioensvoorspelling |
| `top_scorer_predictions.csv` | 6 anti-topscorers |

## Tests

```bash
pytest
pytest --cov=losing_is_more_important
```

## Projectstructuur

```
losing_is_more_important/
  cli.py                  # Typer CLI
  scorito_client.py       # GET-only Scorito client
  data_loader.py          # CSV + normalisatie
  fifa_strength.py        # FIFA → lambda
  poisson_model.py        # Poisson scorematrix
  losing_twist.py         # Uitslag omdraaien
  predictor.py            # Voorspellingspipeline
  tournament_simulator.py # Groep + knock-out simulatie
  champion_selector.py    # Kampioen uit simulatie
  top_scorer_selector.py  # 6 anti-topscorers
  exporter.py             # CSV export
config.yaml
data/
  cache/                  # Scorito cache
  *.example.csv           # Voorbeelddata
output/
tests/
```

## Inspiratie

- [Pouletips AI-experiment](https://pouletips.nl/ai-experiment/) — Poisson + ranking voor poulevoorspellingen
- [Scorito](https://www.scorito.com) — WK-poule platform

## Licentie

MIT

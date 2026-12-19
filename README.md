# IPL Analysis

College exercise in data collection and cleaning. It uses 1,122 cricket matches from the Indian Premier League.

![Ten players with the most sixes](docs/images/sixes.png)

## What is inside

- `Extraction.ipynb` collects scorecards from howstat.com.
- `Preprocess.ipynb` cleans them, draws charts and trains a model.
- The data folder holds 17,111 batting and 13,169 bowling records, and 260,920 single balls.

## Can it predict runs?

Not well. The model sees only player, ground and opponent.

| Random forest | Average error, runs |
|---|---|
| First model | 16.4 |
| 200 trees, depth 10 | 15.3 |
| Same model, five-fold check | 15.6 |

**Correction.** An earlier version of this page said 11.4 runs. The notebook does not show that number. A later cell prints 0.78. That is far too good for these inputs and points to a leak, so do not use it.

## Run it

```bash
git clone https://github.com/rajmodi262/IPL-ANALYSIS.git
cd IPL-ANALYSIS
pip install -r requirements.txt
jupyter notebook
```

## Limits

- Form, pitch and batting position are missing. They matter more than the ground.
- The scraper depends on the layout of one website.

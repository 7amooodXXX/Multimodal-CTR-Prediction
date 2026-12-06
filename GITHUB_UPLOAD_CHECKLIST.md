# GitHub publication checklist

Use this checklist before pushing the project.

## Required project files

- [ ] Add `README.md` at the repository root.
- [ ] Add the `assets/` directory with the graphical abstract and result charts.
- [ ] Add the project-specific `.gitignore`.
- [ ] Add `requirements.txt`.
- [ ] Restore `src/mmctr_utils.py` from the original Google Drive project. It is imported by notebooks 04–07 and the Upgrade notebooks but was not present in the uploaded ZIP.
- [ ] Keep the 12 executed notebooks and the selected result figures / summaries.

## Keep large external data out of GitHub

- [ ] Do not commit the raw MicroLens Parquet dataset.
- [ ] Do not commit large `.pkl` experiment-run files.
- [ ] Do not commit `.pt` / `.pth` model checkpoints unless you deliberately choose a suitable external artifact store.
- [ ] Keep the `.npy` embedding files only if you want the repository to contain the generated embedding artifacts; each supplied embedding file is below GitHub's 100 MB per-file limit.

## Accuracy and documentation

- [ ] Keep the wording `validation AUC = 0.8763`; do not label it as the official hidden-test CodaBench score.
- [ ] Explain that the validation/test users are unseen in the training split and that the split is user-disjoint, not chronological.
- [ ] Keep the final prediction archive `Upgrade/submission/prediction_upgrade.zip` if you want to share the generated test predictions.
- [ ] Verify every relative image path in `README.md` after copying the files into the repository root.
- [ ] Review notebooks for credentials, personal Drive paths, and other private information before making the repository public.
- [ ] Add a `LICENSE` only after choosing a license you are authorized to apply.

## Final local checks

Run these commands from the project root:

```bash
git status --short
git check-ignore -v data/MicroLens_1M_x2/train.parquet
git check-ignore -v Upgrade/results/U2_runs.pkl
git check-ignore -v Upgrade/results/U2_modele_final.pt
```

The `.gitignore` checks should show the matching ignore rules. Then review the staged files before committing:

```bash
git add .
git status
```

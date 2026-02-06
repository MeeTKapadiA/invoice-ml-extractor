# Push this project to a new GitHub repo

## 1. Create a new repo on GitHub

1. Go to [github.com](https://github.com) and sign in.
2. Click **+** (top right) → **New repository**.
3. Set:
   - **Repository name:** e.g. `invoice-ml-extractor`
   - **Description:** (optional) e.g. `ML-based invoice field extraction (LayoutLMv3)`
   - **Public** (or Private).
   - **Do not** check “Add a README” (you already have one).
4. Click **Create repository**.

## 2. Push from your computer

Open a terminal in the project folder (`D:\Invoice-extractor`) and run:

```bash
# Initialize git (if not already)
git init

# Add all files (respects .gitignore)
git add .

# First commit
git commit -m "Initial commit: Invoice ML extractor"

# Add your new GitHub repo as remote (replace YOUR_USERNAME and REPO_NAME with yours)
git remote add origin https://github.com/YOUR_USERNAME/REPO_NAME.git

# Push (use main or master depending on your default branch)
git branch -M main
git push -u origin main
```

**Example** if your repo is `https://github.com/meet/invoice-ml-extractor`:

```bash
git remote add origin https://github.com/meet/invoice-ml-extractor.git
git branch -M main
git push -u origin main
```

## 3. What is not pushed (.gitignore)

- `checkpoints/`, `runs/` (trained models – large)
- `frontend/node_modules/`, `frontend/dist/`
- `.venv/`, `__pycache__/`
- `data/annotations/*.pdf`, `data/images/` (to keep repo small)

To **include sample PDFs** in the repo, remove or edit these lines in `.gitignore`:

```
data/annotations/*.pdf
data/images/
```

Then run `git add .` and `git commit -m "Add sample invoices"` and `git push`.

## 4. Later: push changes

```bash
git add .
git commit -m "Describe your change"
git push
```

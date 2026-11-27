# GitHub setup

You do the git and GitHub steps yourself. Nothing here has been committed or pushed.

## 1. Check the clone

```bash
cd /Users/idriouich/Documents/workplace/AIActComplianceByDesign/MitigateYourBias
git remote -v     # should show git@github.com:AmadeusITGroup/MitigateYourBias.git
git status        # new files should be untracked, .env must not be listed
```

If the remote is missing:

```bash
git remote add origin git@github.com:AmadeusITGroup/MitigateYourBias.git
```

## 2. Push

Run `./validate.sh` and go through PRE_PUSH_CHECKLIST.md first. Then:

```bash
git add .
git status        # read the list once more
git commit -m "feat: initial release of MitigateYourBias"
git push -u origin main
```

## 3. GitHub environments for PyPI

In the repo: Settings > Environments > New environment. Create `pypi` and `testpypi`. The publish workflow refers to these names. See RELEASING.md for the PyPI side.

## GitHub About box

The About box is a repository setting, so it cannot come from a file. Set it with the command below, or in the repo page: the gear icon next to About.

Description (under 120 characters):

```
Find bias in model decisions, reduce it, and write the EU AI Act evidence report. CLI and Streamlit app.
```

Website:

```
https://pypi.org/project/MitigateYourBias/
```

Topics: fairness, bias-detection, bias-mitigation, responsible-ai, eu-ai-act, ai-compliance, machine-learning, streamlit, python, trustworthy-ai

Command:

```bash
gh repo edit AmadeusITGroup/MitigateYourBias \
  --description "Find bias in model decisions, reduce it, and write the EU AI Act evidence report. CLI and Streamlit app." \
  --homepage "https://pypi.org/project/MitigateYourBias/" \
  --add-topic fairness --add-topic bias-detection --add-topic bias-mitigation \
  --add-topic responsible-ai --add-topic eu-ai-act --add-topic ai-compliance \
  --add-topic machine-learning --add-topic streamlit --add-topic python \
  --add-topic trustworthy-ai
```

In the About dialog, also tick Releases and Packages so they show in the sidebar.

Social preview: Settings > General > Social preview, upload a 1280x640 image with the project name and the before and after chart from the demo.

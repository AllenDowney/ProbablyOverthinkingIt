# pip install jupyter-book
# pip install ghp-import

# Build the Jupyter book version

# copy the notebooks
# New notebooks: tag code cells first (convention in check_tags.py; `python jb/check_tags.py --examples`)
cp ../notebooks/gaussian.ipynb .
cp ../notebooks/inspection.ipynb .
cp ../notebooks/preston.ipynb .
cp ../notebooks/lognormal.ipynb .
cp ../notebooks/nbue.ipynb .
cp ../notebooks/berkson.ipynb .
cp ../notebooks/birthweight.ipynb .
cp ../notebooks/longtail.ipynb .
cp ../notebooks/base_rate.ipynb .
cp ../notebooks/simpson.ipynb .
cp ../notebooks/progress.ipynb .
cp ../notebooks/overton.ipynb .
cp ../notebooks/overton_irt.ipynb .
cp ../examples/ansur_pca.ipynb .
cp ../examples/ideology_gap.ipynb .
cp ../examples/midlife.ipynb .
cp ../examples/ctokens.ipynb .
cp ../examples/florida.ipynb .
cp ../examples/sobriety.ipynb .
cp ../examples/chile.ipynb .
cp ../examples/cricket.ipynb .
cp ../examples/firm_size.ipynb .
cp ../examples/firm_size_revenue.ipynb .
cp ../examples/firm_size_france.ipynb .

# build the HTML version
jb build .

# push it to GitHub
ghp-import -n -p -f _build/html

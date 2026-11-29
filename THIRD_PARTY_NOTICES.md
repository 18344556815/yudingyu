# Third-party components and data

This package contains the author's SMLDR experiment scripts and a D3Rec preprocessing
component. D3Rec upstream: https://github.com/c0natus/D3Rec
The existing D3Rec CC BY 4.0 license is preserved in `preprocessing/LICENSE`.
It is not a blanket license for SMLDR or for any dataset. SMLDR's own code license
has not yet been selected by the authors.

RecBole is an external dependency: https://github.com/RUCAIBox/RecBole
SASRec and BERT4Rec implementations are imported from RecBole.

MovieLens source: https://grouplens.org/datasets/movielens/1m/
Consult its original README before redistributing processed interactions:
https://files.grouplens.org/datasets/movielens/ml-1m-README.txt

Anime and Steam Game files originate from the local D3Rec-aligned benchmark.
The precise upstream dataset versions and redistribution terms still require
confirmation. The repository does not grant any dataset redistribution rights.
Processed archives are included in `data/`. Their inclusion does not replace
the original dataset terms or grant additional rights; the MovieLens README
requires separate permission for redistribution. The dataset provenance and
licensing limitations above remain applicable.

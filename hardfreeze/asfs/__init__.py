"""
asfs – the Artificial Structure Function Search (ASF-S) maths, paper Eq. 1–11.

afc.py, pg.py and contrast.py are vendored unchanged in substance from the W1 reproduction
(ASF-S repository, commit 3f08f77, studies/cifar10-repro/asfs/), whose steps 0–7 were checked against the
paper. pipeline.py adds what task-incremental learning needs: a sample-count policy and an explicit error when
principal gradient importance is undefined. single_image.py is the exception: it follows the authors' own scripts, not
the paper, for the pgi_literal scorer.
"""

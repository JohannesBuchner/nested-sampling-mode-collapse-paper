PY = /mnt/playground/conda-envs/modecollapse/bin/python

.PHONY: all campaign analysis curves conditioned plane margin eggbox clean

all: analysis

campaign:
	$(PY) campaign.py gauss --M 2 --K 40  --ndim 8 --sampler slice --nruns 400 --procs 8
	$(PY) campaign.py gauss --M 2 --K 100 --ndim 8 --sampler slice --nruns 200 --procs 8
	$(PY) campaign.py gauss --M 2 --K 200 --ndim 8 --sampler slice --nruns 100 --procs 8
	$(PY) campaign.py gauss --M 4 --K 40  --ndim 8 --sampler slice --nruns 400 --procs 8
	$(PY) campaign.py gauss --M 4 --K 100 --ndim 8 --sampler slice --nruns 200 --procs 8
	$(PY) campaign.py gauss --M 4 --K 200 --ndim 8 --sampler slice --nruns 100 --procs 8
	$(PY) campaign.py gauss --M 2 --K 10  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 2 --K 14  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 2 --K 20  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 2 --K 28  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 2 --K 40  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 2 --K 56  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 2 --K 80  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 2 --K 112 --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 10  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 14  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 20  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 28  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 40  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 56  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 80  --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py gauss --M 4 --K 112 --ndim 2 --sampler slice --nruns 300 --procs 8
	$(PY) campaign.py eggbox --K 200 --nruns 200 --nsteps 4 --procs 8
	$(PY) campaign.py eggbox --K 400 --nruns 150 --nsteps 4 --procs 8
	$(PY) campaign.py eggbox --K 800 --nruns 100 --nsteps 4 --procs 8
	$(PY) dynesty_eggbox.py --K 200 --nruns 200 --procs 8
	$(PY) dynesty_eggbox.py --K 400 --nruns 150 --procs 8
	$(PY) dynesty_eggbox.py --K 800 --nruns 100 --procs 8
	$(PY) campaign.py margin --procs 8

analysis:
	$(PY) analyze.py curves conditioned plane margin eggbox

FROM continuumio/miniconda3
RUN conda update conda -y
RUN python -m pip install --upgrade pip

RUN conda install -c conda-forge mpi4py openmpi
RUN pip install pytest
RUN adduser --disabled-password --gecos "" gitlab-runner
RUN chown -R gitlab-runner:gitlab-runner /home/gitlab-runner

USER gitlab-runner

RUN pip install "dynamiks[test] @ git+https://gitlab.windenergy.dtu.dk/DYNAMIKS/dynamiks.git" --user

RUN git config --global --add safe.directory '*'

FROM continuumio/anaconda3
RUN conda update conda -y
RUN conda install python=3.11 -y
RUN python -m pip install --upgrade pip
# RUN pip install "psutil~=5.0" --upgrade # >= 5.9 & <6
RUN pip install "dynamiks[test] @ git+https://gitlab.windenergy.dtu.dk/DYNAMIKS/dynamiks.git"
# --ignore-installed tbb
RUN python -c "from wetb.utils.installer import install_hawc2_dtu_license; install_hawc2_dtu_license()"


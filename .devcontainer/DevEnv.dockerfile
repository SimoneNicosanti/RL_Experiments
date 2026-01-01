FROM python:3.12-slim-bookworm

RUN apt-get update 

## Customuser setup
RUN useradd -m -s /bin/bash customuser
RUN apt-get install -y sudo
RUN echo "customuser:password" | chpasswd
RUN usermod -aG sudo customuser

## Environment Set-Up
## Creating as customuser to use pip in the container
# USER customuser
# RUN python3 -m venv /home/customuser/venv
# ENV PATH="/home/customuser/venv/bin:$PATH"
# RUN pip install --upgrade pip setuptools wheel
# USER root

## Gymnasium
RUN pip install gymnasium
RUN pip install notebook
RUN pip install scipy
RUN pip install scikit-optimize
RUN pip install pygame
RUN pip install matplotlib
RUN pip install rich
RUN pip install "ray[tune]"
RUN pip install "gymnasium[box2d]"
RUN pip install "gymnasium[other]"




## Clear apt cache
# RUN rm -rf /var/lib/apt/lists/*

## Set user
USER customuser

CMD ["bash"]
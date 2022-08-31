<!-- PROJECT LOGO -->
<br />
<div align="center">
  <!--<a href="https://github.com/github_username/repo_name">
    <img src="images/logo.png" alt="Logo" width="80" height="80">
  </a>-->

<h3 align="center">DeepBSDE</h3>
<h4 align="center">Created by Federico Glancszpigel & Pablo Macri</h4>
<h4 align="center">Colaboration of Universidad de San Andres & MRM Analytics</h4>

  <p align="center">
    <!--<br />
    <a href="https://github.com/github_username/repo_name"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="https://github.com/github_username/repo_name">View Demo</a>
    ·
    <a href="https://github.com/github_username/repo_name/issues">Report Bug</a>
    ·
    <a href="https://github.com/github_username/repo_name/issues">Request Feature</a>-->
  </p>
</div>

DeepBSDE is a package for solving Partial Differential Equations (PDEs) with neural networks. In particular, 
the package was designed for non-linear pricing of financial derivatives.

<!-- GETTING STARTED -->
## Getting started

Welcome to DeepBSDE This README will guide you through the process of setting-up the framework and getting started.

**(1)** Open your command prompt (terminal in mac, CMD in windows) and type

```
git clone https://github.com/fedeglan/DeepBSDE
```

Or, you can download GitHub desktop and clone the repository with the UI's tools.

**(2)** Create a virtual environment in your computer with the name "deepbsde_env". Open your command prompt and type:

```
conda create --name deepbsde_env python=3.9.7
```
And then activate the environemnt by typing

```
conda activate deepbsde_env
```

**(3)** With your environment activated, go to the UniversalFraudDetection directory in your computer 

```
cd C:\Users\...\UniversalFraudDetection
```
and install the required packages by typing in the command prompt

```
pip install -r requirements.txt
```

**(4)** Launch the documentation locally in your computer by typing
```
mkdocs serve
```
Your command prompt will indicate the local server were the documentation is being hosted. For example: http://127.0.0.1:8000/.

**(5)** Continue in the documentation.

**(ALTERNATIVE)** You can clone this repository into a drive and import the package to Google Colab. This is recommended, 
given Colab has very good GPUs optimized for tensorflow code.


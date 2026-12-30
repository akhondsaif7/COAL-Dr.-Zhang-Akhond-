import os

# This folder (oracle_cb/), derived from the file's own location so the paths keep
# working wherever the checkout lives and whatever it is called.
# The trailing slash is required: callers concatenate directly, e.g.
#     np.load(settings.BASE_DIR + "data/MQ2008_train.npz")
BASE_DIR = os.path.dirname(os.path.abspath(__file__)).replace(os.sep, "/") + "/"
DATA_DIR = BASE_DIR + "data/"

# Cluster runs only -- parallel.py and remote_job.py read these two, so fill
# them in and uncomment before using either. No local experiment touches them.
# REMOTE_PATH_TO_PYTHON = "/home/REDMOND/akshaykr/anaconda3/bin/python3"
# REMOTE_BASE_DIR = "~/projects/semibandits/code/"

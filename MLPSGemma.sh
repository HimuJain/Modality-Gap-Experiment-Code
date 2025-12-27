#!/bin/bash
#SBATCH --nodelist=datalab-dell
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=1G
#SBATCH --time=0-48:00
#SBATCH --output=Gemma.out
#SBATCH --error=Gemmaerror.out

#virtualenv ~/env
source ~/env/bin/activate
#pip install torch
# pip install --upgrade pillow==11.1.0
# pip install --upgrade transformers==4.48.0
# pip install --upgrade peft==0.15.1
# pip install --upgrade scipy==1.15.2
# pip install --upgrade torchvision==0.21.0
# pip install --upgrade pandas==2.2.3
# pip install scikit-learn
# pip install tensorflow
# pip list
pip install --upgrade transformers

# python test.py

# python MLPprobing.py
# python llmtest.py 
# python testtime.py
# python MLPdebug.py
# python MLPdebug2.py

# python MLPprobingAircraftGemma.py
# python MLPprobingBirdsGemma.py
# python MLPprobingDogsGemma.py
python MLPprobingCarsGemma.py

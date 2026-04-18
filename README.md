# Intent / Outcome Classification

## Problem Statement

Given a conversation transcript, predict a label such as:
- call intent
- conversation outcome
- urgency level
- whether human follow-up is needed

## Solution

Reason for choosing this problem out of two is during the dataset search i found out follwoing dataset which fits best to solve this problem

Dataset: https://www.kaggle.com/datasets/scodepy/customer-support-intent-dataset?resource=download

So here its suprvised classification problem as we have labled data following are the methods came into my mind to solve it:
- Logistic Regression
- SVM
- Naive Byes
- Embedding Base Classification
- Directly Using LLMs

So lets start with straight forward method which is direclty using LLMs to classify. This is best accuate approach if LLMs in large enought to have context for which want to do classifcation but cons about it is its costly and slow on latnecy wise.

Another approach is embedding base classification so embedding are less costlier then LLms they can convert senctence into vector which preserve sementics so there is BERT classifier which kind of end to end classfier for this kind of usecase but again if we compare it with ML base classfier like first three listed one its still costly and slow compare to them

Then when can we use the above approach?
 - If you have small data set
 - Your solution demands dynamic lables
    - For example you are serving varity of restaturent then there u have differnt lable
    - For insurnace comapny it will be different lables
 - Where accurecy is most important
 - You want something quick and easy to go to

Ok now here we have dataset with fixed lable so we can build system which is accurate, cost effective and low latency at same time using machine learning approach.

so now my thinking was between should i use any linear model, decision tree base model but to answer that like how can i convert textual data into mathemetical form so i can build a model. so there are differnt approach among them TI-IDF is lite and effective approach where we weigtage the each word in sentance using it improratance and occurence.

so here we have sparse data and in a way showing linear pattern so decision tree base alorithm will be not better even lets say we use XGBoost it will be expensive to train compare to liner algo with giving same accurency. now for naive byes its very good for classification but it do word level probalbity for class so here each word independent which kind of not preserve the word relation and in our usecase that will be not helpful. so now we have logisitic regression and svm i think for both like i am having confusion which to pick so i decided to kind of decided to train model for both and then after evaluation i will decided which to go for.


## MLOps/Flow/Architecture

- Data Pipeline:

Here as i mentioned above i downloaded that dataset in dataset folder. now this dataset only had intent lable but as this problem require to output lables like outcome, urgencym human follow up needed. so to able to predict all those lable we should have them during training to train on so i created llm base data pipeline which concurrenty in batch and generates the labled_data.csv.

- Training:

    - Single Model vs Multiple Model:
        - Here we have to classify multiple class/lables so if we train single model it will be complex to convert output probalbity from model to map it to multiple lables and even we cant gurantee accuracy for that
        - So decided to train model for each output lables (["intent", "urgency", "conversation_outcome", "human_followup_needed"])
    - As mentioned above trained logsitic regression and svm for each labled
    - Now time for evaluation
        - so we have Accuracy, Precision and Recall
        - Accuracy will fail where particular class is to much dominated means imbalance of class
        - Precision will tell like out of all prediction how much really were true
        - Recall will tell like out of all right class how much it able to predict right
        - So mix of recall and precision is right way to evaluate the model which is F!
    - So model with best F1 for particular lable got selected and it create model_selection.json

- Inference:
    - I have fast api base backend which uses model_selection.json. to load the releveant model for particular lable then when we call the /predict api
    - first sentence converted to vecotor using TF-IDF
    - send to each model ["intent", "urgency", "conversation_outcome", "human_followup_needed"] get the output and send in api response

## To Run:

- use venv and activate it
- install dpes with "pip install -r requirements.txt"

- data_pipline:
    - needs aws bedrock configure in .env
    - RUN: python -m data_pipeline.labeler
    - outputs the labeled_data.csv in same folder

- training:
    - data_pipeline should have present labeled_data.csv
    - RUN: python -m training.train
    - outputs the model in models/ folder and model_selection.json in same folder

- inference:
    - models should be models folder
    - model_selection.json should be in training folder
    - RUN: python -m uvicorn inference.api:app
    - Then use postman or curl:
    - curl --location 'http://127.0.0.1:8000/predict' \
        --header 'Content-Type: application/json' \
        --data '{

        "transcript": "Hi, I saw your offer but I’m not sure this is the right time for me.",
        "call_duration_sec": 124,
        "language": "en"
        }'

## From prototype to production:

- First creating robust data pipeline which gather data set from outside aswell as for feedback loop from recent conversation use Large Models to do labeling
- Certain interal re training and on the basis of evaluation upgrading or keeping the ML model
- using models registery to maintain differnet version of ml models
- now if dont want to worry about like inference scaling then using service like aws segamker for inference or basically creating auto scalable gpu/cpu server cluster for inference
- here i mentioned to use svm/logisitc regression but as per required perfection, latency using different model for different feature in the system
- Attaching human feedback mechanisam in UI/UX or background service which keep evaluate the predictions to monitor the health/performance of model 

# AudenaAssignment

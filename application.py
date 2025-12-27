from flask import Flask,jsonify,render_template,request
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import pickle
import os


application = Flask(__name__, static_folder='templates', static_url_path='/static')
app=application 

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ridge_path = os.path.join(BASE_DIR, 'models', 'ridge.plk')
scaler_path = os.path.join(BASE_DIR, 'models', 'scaler.plk')
try:
    with open(ridge_path, 'rb') as f:
        ridge_model = pickle.load(f)
except FileNotFoundError:
    raise FileNotFoundError(f"Model file not found: {ridge_path}")
try:
    with open(scaler_path, 'rb') as f:
        standard_scaler = pickle.load(f)
except FileNotFoundError:
    raise FileNotFoundError(f"Scaler file not found: {scaler_path}")



@app.route("/")
def index():
    return render_template('index.html')

@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():



    
    if request.method =="POST":
        Temperature=float(request.form.get("Temperature"))
        RH=float(request.form.get("RH"))
        Ws=float(request.form.get("Ws"))
        Rain=float(request.form.get("Rain"))
        FFMC=float(request.form.get("FFMC"))
        DMC=float(request.form.get("DMC"))
        DC=float(request.form.get("DC"))
        ISI=float(request.form.get("ISI"))
        BUI=float(request.form.get("BUI"))
        Classes=float(request.form.get("Classes"))
        Region=float(request.form.get("Region"))

        new_data_scaled=standard_scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,DC,ISI,BUI,Classes,Region]])
        result = ridge_model.predict(new_data_scaled)
        
        # Clamp prediction to valid percentage range [0, 1]
        result = np.clip(result[0], 0, 1)

        return render_template('home.html', result=result)
    


    else:
        return render_template('home.html', result=None)

if __name__=="__main__":
    app.run(host="0.0.0.0",debug=True)
from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.cluster import KMeans

app = Flask(__name__)

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

# Select Annual Income & Spending Score
X = data[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Train KMeans model
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/data')
def get_data():
    cluster_data = []

    for i in range(len(X)):
        cluster_data.append({
            "income": int(X[i][0]),
            "score": int(X[i][1]),
            "cluster": int(clusters[i])
        })

    return jsonify(cluster_data)

@app.route('/predict', methods=['POST'])
def predict():
    income = int(request.form['income'])
    score = int(request.form['score'])

    prediction = kmeans.predict([[income, score]])

    result = f"Customer belongs to Cluster {prediction[0] + 1}"

    return render_template("index.html", result=result)

if __name__ == '__main__':
    app.run(debug=True)
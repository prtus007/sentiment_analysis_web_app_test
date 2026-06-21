from flask import Flask,request,jsonify,render_template
import pickle
import sqlite3
from  datetime import datetime
app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))

vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

def create_database():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    feedback TEXT,
    sentiment TEXT,
    time TEXT
    )
    """)

    conn.commit()
    conn.close()

create_database()

@app.route("/")
def home():
        return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
        try:
            feedback = request.form.get("feedback")

            data = vectorizer.transform([feedback])

            result = model.predict(data)[0]

            #saving history

            conn=sqlite3.connect('database.db')

            cursor = conn.cursor()
            cursor.execute("INSERT INTO history(feedback,sentiment,time) VALUES(?,?,?)",
                           (
                               feedback, result, str(datetime.now())
                           )

                           )

            conn.commit()
            conn.close()

            return jsonify({
                "Feedback": feedback,
                "Sentiment": result,
            })

        except Exception as e:
            return jsonify({
                "Error": str(e),
            })

if __name__ == "__main__":
            app.run(debug=True)

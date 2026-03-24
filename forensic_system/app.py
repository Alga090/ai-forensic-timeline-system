from flask import Flask, render_template, request, redirect, url_for, session, send_file
import os

from modules.parser import parse_file
from modules.triage import run_triage
from modules.genetic import run_genetic_algorithm
from modules.hashchain import build_hash_chain, add_integrity_flag
from modules.report import generate_report

app = Flask(__name__)
app.secret_key = "secret123"   # required for login sessions

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"txt", "csv", "json"}

latest_df = None

# 🔐 Demo credentials
USERNAME = "admin"
PASSWORD = "1234"


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# 🔐 LOGIN PAGE
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = request.form.get("username")
        pwd = request.form.get("password")

        if user == USERNAME and pwd == PASSWORD:
            session["logged_in"] = True
            return redirect(url_for("index"))
        else:
            return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")


# 🔓 LOGOUT
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# 🧠 MAIN DASHBOARD
@app.route("/", methods=["GET", "POST"])
def index():
    global latest_df

    # 🔐 BLOCK if not logged in
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    if request.method == "POST":
        file = request.files.get("file")

        if not file or file.filename == "":
            return render_template("index.html")

        if file and allowed_file(file.filename):
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            try:
                df = parse_file(filepath)
                df = run_triage(df)
                df, meta = run_genetic_algorithm(df)
                df = build_hash_chain(df)
                df = add_integrity_flag(df)

                latest_df = df

                filtered_df = df[df["risk_label"].isin(["HIGH", "MEDIUM"])]

                if filtered_df.empty:
                    filtered_df = df

                display_df = filtered_df[[
                    "timestamp",
                    "sender",
                    "message",
                    "risk_label",
                    "risk_score"
                ]]

                def highlight_risk(row):
                    if row["risk_label"] == "HIGH":
                        return ['background-color: #660000; color: white'] * len(row)
                    elif row["risk_label"] == "MEDIUM":
                        return ['background-color: #4d1a00; color: white'] * len(row)
                    else:
                        return ['background-color: #003300; color: white'] * len(row)

                styled_df = display_df.style.apply(highlight_risk, axis=1)
                table = styled_df.to_html()

                return render_template("index.html", table=table, meta=meta)

            except Exception as e:
                return render_template("index.html", error=str(e))

    return render_template("index.html")


# 📄 DOWNLOAD REPORT
@app.route("/download")
def download():
    global latest_df

    if not session.get("logged_in"):
        return redirect(url_for("login"))

    if latest_df is None:
        return "No data available"

    file_path = generate_report(latest_df)
    return send_file(file_path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
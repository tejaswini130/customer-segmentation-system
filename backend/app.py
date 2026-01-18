import os
import pandas as pd
from flask import Flask, render_template, request, redirect, session, send_file
from functools import wraps
from db import Feedback
from ml_compare import compare_clustering_algorithms
from bi_engine import revenue_and_customer_share, generate_marketing_strategy
from predictor import train_model, predict_cluster
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import DBSCAN
from flask import flash
from sklearn.preprocessing import StandardScaler
from db import init_db, Session, User, Upload
from ml_model import compute_clusters, marketing_strategy

# PDF libs
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__, static_folder="static")

app.secret_key = "secret123"

UPLOAD_FOLDER = "uploads"
REPORT_FOLDER = "reports"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

init_db()

# ---------------- AUTH ----------------
def login_required(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if "user_id" not in session:
            return redirect("/login")
        return f(*args, **kwargs)
    return wrap
def admin_required(f):
    @wraps(f)
    def wrap(*args, **kwargs):
        if session.get("role") != "admin":
            flash("Admin access required 🔒", "error")
            return redirect("/admin_login")
        return f(*args, **kwargs)
    return wrap

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":

        if request.form["password"] != request.form["confirm_password"]:
            flash("Passwords do not match ❌", "error")
            return redirect("/register")

        db = Session()
        db.add(User(
            username=request.form["username"],
            password=request.form["password"]
        ))
        db.commit()
        db.close()

        flash("Registration successful Please login", "success")
        return redirect("/login")

    return render_template("register.html")




@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        db = Session()
        user = db.query(User).filter_by(
            username=request.form["username"],
            password=request.form["password"]
        ).first()
        db.close()

        if user:
            session["user_id"] = user.id
            session["role"] = user.role
            flash("Login successful 🎉", "success")
            return redirect("/dashboard")
        else:
            flash("Invalid username or password ❌", "error")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

@app.route("/dashboard")
@login_required
def dashboard():
    db = Session()
    if session["role"] == "admin":
        uploads = db.query(Upload).all()
    else:
        uploads = db.query(Upload).filter_by(
            user_id=session["user_id"]
        ).all()
    db.close()
    return render_template("dashboard.html", uploads=uploads)

@app.route("/upload", methods=["POST"])
@login_required
def upload():
    f = request.files["file"]
    path = os.path.join(UPLOAD_FOLDER, f.filename)
    f.save(path)

    db = Session()
    db.add(Upload(
        filename=f.filename,
        user_id=session["user_id"]
    ))
    db.commit()
    db.close()

    flash("File uploaded successfully ", "success")
    return redirect("/dashboard")

@app.route("/feedback", methods=["POST"])
@login_required
def feedback():
    db = Session()
    fb = Feedback(
        name=request.form["name"],
        email=request.form["email"],
        message=request.form["message"]
    )
    db.add(fb)
    db.commit()
    db.close()
    return redirect("/dashboard")

@app.route("/cluster/<filename>")
@login_required
def cluster(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    # Read file based on extension
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    elif filename.lower().endswith(".xlsx") or filename.lower().endswith(".xls"):
        df = pd.read_excel(file_path)
    else:
        return "Unsupported file format"

    # Clustering
    labels = compute_clusters(df)
    df["Cluster"] = labels

    # Insights
    counts = df["Cluster"].value_counts().to_dict()
    strategies = {c: marketing_strategy(c) for c in counts}

    return render_template(
    "cluster_insights.html",
    counts=counts,
    strategies=strategies,
    labels=list(counts.keys()),
    values=list(counts.values()),
    filename=filename
)


# ---------------- PDF GENERATION (INLINE) ----------------
def generate_pdf(filename, counts, strategies):
    pdf_path = os.path.join(REPORT_FOLDER, f"{filename}_report.pdf")

    doc = SimpleDocTemplate(pdf_path)
    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("Customer Segmentation Report", styles["Title"]))

    for c in counts:
        content.append(
            Paragraph(
                f"Cluster {c}: {counts[c]} customers<br/>"
                f"Strategy: {strategies[c]}",
                styles["Normal"]
            )
        )

    doc.build(content)
    return pdf_path

@app.route("/download/<filename>")
@login_required
def download(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    # Read file based on extension
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    elif filename.lower().endswith(".xlsx") or filename.lower().endswith(".xls"):
        df = pd.read_excel(file_path)
    else:
        return "Unsupported file format"

    labels = compute_clusters(df)
    df["Cluster"] = labels

    counts = df["Cluster"].value_counts().to_dict()
    strategies = {c: marketing_strategy(c) for c in counts}

    pdf_path = generate_pdf(filename, counts, strategies)
    return send_file(pdf_path, as_attachment=True)
@app.route("/admin")
@login_required
def admin():
    # Allow only admin
    if session.get("role") != "admin":
        return redirect("/login")

    db = Session()
    feedbacks = db.query(Feedback).order_by(Feedback.id.desc()).all()
    uploads = db.query(Upload).all()
    db.close()

    return render_template(
        "admin.html",
        feedbacks=feedbacks,
        uploads=uploads
    )


@app.route("/admin_login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        if request.form["password"] == "admin123":
            db = Session()
            admin = db.query(User).filter_by(username="admin").first()

            if not admin:
                admin = User(
                    username="admin",
                    password="admin123",
                    role="admin"
                )
                db.add(admin)
                db.commit()

            session["user_id"] = admin.id
            session["role"] = "admin"
            db.close()

            flash("Admin login successful 🔐", "success")
            return redirect("/admin")

    return render_template("admin_login.html")

@app.route("/admin/reports")
@admin_required
def admin_reports():
    files = os.listdir(UPLOAD_FOLDER)
    return render_template("admin_reports.html", files=files)
# ---------------- ADMIN CONTROLS ----------------

@app.route("/admin/preview/<filename>")
@admin_required
def admin_preview(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    preview = df.head(5).to_dict(orient="records")
    columns = df.columns.tolist()

    return render_template(
        "admin_preview.html",
        filename=filename,
        columns=columns,
        rows=preview
    )


@app.route("/admin/delete/<filename>")
@admin_required
def admin_delete(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    # Delete file
    if os.path.exists(file_path):
        os.remove(file_path)

    # Delete DB record
    db = Session()
    db.query(Upload).filter_by(filename=filename).delete()
    db.commit()
    db.close()

    flash("Dataset deleted successfully ❌", "success")
    return redirect("/admin")


@app.route("/admin/report/<filename>")
@admin_required
def admin_download_report(filename):
    # Reuse existing unified report logic
    return redirect(f"/report/{filename}")
@app.route("/feedback/delete/<int:fid>")
@login_required
def delete_feedback(fid):
    db = Session()

    fb = db.query(Feedback).filter_by(id=fid).first()

    if fb:
        db.delete(fb)
        db.commit()
        flash("Feedback deleted successfully ❌", "success")

    db.close()
    return redirect("/dashboard")

@app.route("/compare/<filename>")
@login_required
def compare_algorithms(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    # ✅ Handle CSV and Excel safely
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    elif filename.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(file_path)
    else:
        return "Unsupported file format", 400

    results = compare_clustering_algorithms(df)
    return render_template("compare.html", results=results, filename=filename)

@app.route("/bi/<filename>")
@login_required
def bi_insights(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    # ---- Read file safely ----
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    elif filename.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(file_path)
    else:
        return "Unsupported file format", 400

    # ---- Run clustering (reuse existing logic safely) ----
    labels = compute_clusters(df)[0]
    df["Cluster"] = labels

    # ---- Revenue & Customer Contribution ----
    numeric_cols = df.select_dtypes(include="number").columns
    monetary_col = numeric_cols[-1]

    total_customers = len(df)
    total_revenue = df[monetary_col].sum()

    summary = []
    for cluster, group in df.groupby("Cluster"):
        summary.append({
            "cluster": int(cluster),
            "customers_pct": round((len(group) / total_customers) * 100, 2),
            "revenue_pct": round((group[monetary_col].sum() / total_revenue) * 100, 2)
        })

    # ---- RFM-based Strategy Generation (SAFE) ----
    date_col = df.select_dtypes(include=["datetime64", "object"]).columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    snapshot_date = df[date_col].max()

    strategies = {}
    for cluster, group in df.groupby("Cluster"):
        recency = (snapshot_date - group[date_col].max()).days
        frequency = len(group)
        monetary = group[monetary_col].sum()

        strategies[int(cluster)] = generate_marketing_strategy(
            recency=recency,
            frequency=frequency,
            monetary=monetary
        )

    return render_template(
        "bi_insights.html",
        summary=summary,
        strategies=strategies,
        filename=filename
    )
@app.route("/predict/<filename>", methods=["GET", "POST"])
@login_required
def predict_customer(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    labels = compute_clusters(df)[0]
    df["Cluster"] = labels

    train_model(df)

    prediction = None
    strategy = None

    if request.method == "POST":
        input_data = {
            "Age": float(request.form["age"]),
            "Income": float(request.form["income"]),
            "Spending": float(request.form["spending"])
        }

        prediction = predict_cluster(input_data)
        flash("Prediction generated successfully 🤖", "info")

        if prediction == 0:
            strategy = "Standard promotions and engagement campaigns"
        elif prediction == 1:
            strategy = "Discount bundles and cross-selling offers"
        else:
            strategy = "Loyalty programs and premium offers"

    return render_template(
        "predict.html",
        filename=filename,
        prediction=prediction,
        strategy=strategy
    )

@app.route("/report/<filename>")
@login_required
def unified_report(filename):
    file_path = os.path.join(UPLOAD_FOLDER, filename)

    # ---------- LOAD DATA ----------
    if filename.lower().endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    # ---------- PREPARE NUMERIC DATA ----------
    numeric = df.select_dtypes(include="number").fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(numeric)

    # ---------- K-MEANS (MAIN CLUSTERING) ----------
    kmeans = KMeans(n_clusters=3, random_state=42)
    km_labels = kmeans.fit_predict(X_scaled)
    df["Cluster"] = km_labels.astype(int)

    km_score = round(silhouette_score(X_scaled, km_labels), 3)

    # ---------- HIERARCHICAL ----------
    hc = AgglomerativeClustering(n_clusters=3)
    hc_labels = hc.fit_predict(X_scaled)
    hc_score = round(silhouette_score(X_scaled, hc_labels), 3)

    # ---------- DBSCAN ----------
    dbs = DBSCAN(eps=1.2, min_samples=5)
    db_labels = dbs.fit_predict(X_scaled)

    if len(set(db_labels)) > 1 and -1 not in set(db_labels):
        db_score = round(silhouette_score(X_scaled, db_labels), 3)
        db_clusters = len(set(db_labels))
    else:
        db_score = "N/A"
        db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)

    # ---------- COMPARISON ----------
    comparison = [
        {
            "algorithm": "K-Means",
            "clusters": 3,
            "score": km_score,
            "pros": "Fast, scalable, easy to interpret",
            "cons": "Needs predefined K"
        },
        {
            "algorithm": "Hierarchical",
            "clusters": 3,
            "score": hc_score,
            "pros": "No predefined K, dendrogram support",
            "cons": "Computationally expensive"
        },
        {
            "algorithm": "DBSCAN",
            "clusters": db_clusters,
            "score": db_score,
            "pros": "Detects noise and arbitrary clusters",
            "cons": "Sensitive to eps parameter"
        }
    ]

    # ---------- CLUSTER DISTRIBUTION ----------
    cluster_counts = (
        df["Cluster"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # ---------- BUSINESS INTELLIGENCE ----------
    monetary_col = numeric.columns[-1]
    total_customers = len(df)
    total_revenue = df[monetary_col].sum()

    bi = []
    for c in sorted(cluster_counts.keys()):
        grp = df[df["Cluster"] == c]
        bi.append({
            "cluster": int(c),
            "customers_pct": round(len(grp) / total_customers * 100, 2),
            "revenue_pct": round(grp[monetary_col].sum() / total_revenue * 100, 2)
        })

    # ---------- AUTO MARKETING STRATEGY ----------
    date_col = df.select_dtypes(include=["datetime64", "object"]).columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    snapshot = df[date_col].max()

    strategies = {}
    for c in sorted(cluster_counts.keys()):
        grp = df[df["Cluster"] == c]

        recency = (snapshot - grp[date_col].max()).days
        frequency = len(grp)
        monetary = grp[monetary_col].sum()

        strategies[int(c)] = generate_marketing_strategy(
            recency=recency,
            frequency=frequency,
            monetary=monetary
        )

    flash("Unified customer intelligence report generated 📊", "success")

    return render_template(
        "unified_report.html",
        filename=filename,
        comparison=comparison,
        clusters=cluster_counts,
        bi=bi,
        strategies=strategies
    )
# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True, port=5050)

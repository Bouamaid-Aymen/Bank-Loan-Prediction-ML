import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import tkinter as tk
from tkinter import ttk, messagebox


df = pd.read_csv("loan_data.csv")


df = df.dropna(subset=["Loan_Status"])
numeric_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=numeric_cols)

categorical_cols = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
df = df.dropna(subset=categorical_cols)


label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

df["Loan_Status"] = df["Loan_Status"].map({"Y":1, "N":0})


X = df.drop(["Loan_ID", "Loan_Status"], axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42)
model.fit(X_train, y_train)

def predict_loan():
    try:
       
        client_data = [
            gender_var.get(),
            married_var.get(),
            dependents_var.get(),
            education_var.get(),
            self_employed_var.get(),
            float(applicant_income_var.get()),
            float(coapplicant_income_var.get()),
            float(loan_amount_var.get()),
            float(loan_term_var.get()),
            float(credit_history_var.get()),
            property_area_var.get()
        ]

        new_client = pd.DataFrame([client_data], columns=X.columns)

        
        for col in categorical_cols:
            le = label_encoders[col]
            new_client[col] = le.transform(new_client[col].astype(str))

       
        prediction = model.predict(new_client)

        
        if prediction[0] == 1:
            messagebox.showinfo("Résultat", "✅ Le prêt bancaire pour ce client est APPROUVÉ")
        else:
            messagebox.showinfo("Résultat", "❌ Le prêt bancaire pour ce client est REFUSÉ")

    except Exception as e:
        messagebox.showerror("Erreur", f"Erreur dans les entrées : {e}")



root = tk.Tk()
root.title("Prédicteur de prêt bancaire")
root.geometry("450x550")

gender_var = tk.StringVar(value="Male")
married_var = tk.StringVar(value="Yes")
dependents_var = tk.StringVar(value="0")
education_var = tk.StringVar(value="Graduate")
self_employed_var = tk.StringVar(value="No")
applicant_income_var = tk.StringVar(value="5000")
coapplicant_income_var = tk.StringVar(value="0")
loan_amount_var = tk.StringVar(value="200")
loan_term_var = tk.StringVar(value="360")
credit_history_var = tk.StringVar(value="1")
property_area_var = tk.StringVar(value="Urban")


options_dict = {
    "Gender": ["Male", "Female"],
    "Married": ["Yes", "No"],
    "Dependents": ["0","1","2","3+"],
    "Education": ["Graduate","Not Graduate"],
    "Self_Employed": ["Yes","No"],
    "Property_Area": ["Urban","Semiurban","Rural"]
}
tk.Label(root, text="Genre :").pack(pady=2)
ttk.Combobox(root, textvariable=gender_var, values=options_dict["Gender"], state="readonly").pack(pady=2)

tk.Label(root, text="Marié(e) ?").pack(pady=2)
ttk.Combobox(root, textvariable=married_var, values=options_dict["Married"], state="readonly").pack(pady=2)

tk.Label(root, text="Nombre de personnes à charge :").pack(pady=2)
ttk.Combobox(root, textvariable=dependents_var, values=options_dict["Dependents"], state="readonly").pack(pady=2)

tk.Label(root, text="Éducation :").pack(pady=2)
ttk.Combobox(root, textvariable=education_var, values=options_dict["Education"], state="readonly").pack(pady=2)

tk.Label(root, text="Travailleur indépendant ?").pack(pady=2)
ttk.Combobox(root, textvariable=self_employed_var, values=options_dict["Self_Employed"], state="readonly").pack(pady=2)

tk.Label(root, text="Zone de propriété :").pack(pady=2)
ttk.Combobox(root, textvariable=property_area_var, values=options_dict["Property_Area"], state="readonly").pack(pady=2)

# Champs numériques
tk.Label(root, text="Revenu demandeur :").pack(pady=2)
tk.Entry(root, textvariable=applicant_income_var).pack(pady=2)

tk.Label(root, text="Revenu co-demandeur :").pack(pady=2)
tk.Entry(root, textvariable=coapplicant_income_var).pack(pady=2)

tk.Label(root, text="Montant prêt :").pack(pady=2)
tk.Entry(root, textvariable=loan_amount_var).pack(pady=2)

tk.Label(root, text="Durée prêt (mois) :").pack(pady=2)
tk.Entry(root, textvariable=loan_term_var).pack(pady=2)

tk.Label(root, text="Historique crédit (1=bon,0=problématique) :").pack(pady=2)
tk.Entry(root, textvariable=credit_history_var).pack(pady=2)

tk.Button(root, text="Prédire le prêt", command=predict_loan, bg="green", fg="white").pack(pady=20)

root.mainloop()

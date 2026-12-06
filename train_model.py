import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import ConfusionMatrixDisplay,accuracy_score,classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

ROOT=os.path.dirname(__file__)
X=pd.read_csv(os.path.join(ROOT,"data","matriks_tfidf_600.csv"))
y=pd.read_csv(os.path.join(ROOT,"data","label_berita.csv"))["label_kategori"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.20,random_state=42,stratify=y)
base_svm=LinearSVC(class_weight="balanced",random_state=42)
model=CalibratedClassifierCV(base_svm,method="sigmoid",cv=3)
model.fit(X_train,y_train)
pred=model.predict(X_test)
labels=sorted(y.unique())
accuracy=accuracy_score(y_test,pred)
report=classification_report(y_test,pred,labels=labels,zero_division=0)
matrix=confusion_matrix(y_test,pred,labels=labels)

print("Accuracy:",round(accuracy,4)); print(report)
os.makedirs(os.path.join(ROOT,"model"),exist_ok=True)
joblib.dump(model,os.path.join(ROOT,"model","linear_svm_calibrated.joblib"))
output_path=os.path.join(ROOT,"hasil_evaluasi_klasifikasi_judul.txt")
with open(output_path,"w",encoding="utf-8") as output:
    output.write("HASIL KLASIFIKASI BERITA DENGAN LINEAR SVM\n")
    output.write("Jumlah dokumen: 600\nFitur TF-IDF: 1000\nPembagian: 80% latih, 20% uji (stratified, random_state=42)\n")
    output.write("Algoritma: LinearSVC dengan kalibrasi sigmoid untuk probabilitas\n")
    output.write("Parameter: class_weight='balanced', random_state=42, cv=3\n")
    output.write(f"Accuracy: {accuracy:.4f}\n\n{report}\n")
    output.write("Confusion matrix (label urut):\n"+str(labels)+"\n"+str(matrix)+"\n")

fig,ax=plt.subplots(figsize=(7,6)); ConfusionMatrixDisplay(matrix,display_labels=labels).plot(cmap="Blues",ax=ax,values_format="d")
ax.set_title("Confusion Matrix - Linear SVM"); fig.tight_layout(); fig.savefig(os.path.join(ROOT,"confusion_matrix.png"),dpi=150); plt.close(fig)

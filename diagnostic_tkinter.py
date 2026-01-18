
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import numpy as np
from sklearn.tree import DecisionTreeClassifier

class DiagnosticMedicalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Système de Diagnostic Médical")
        self.root.geometry("900x650")
        self.root.configure(bg='#f0f0f0')
        
        # Profil de l'utilisateur et historique
        self.profil_utilisateur = None
        self.historique_consultations = []
        
        # Charger les modèles
        self.load_models()
        
        # Créer l'interface
        self.create_widgets()
    
    def load_models(self):
        # Modèle Grippe/Rhume
        X_grippe = [
            [1, 1, 1, 1],  # Grippe
            [1, 0, 1, 0],  # Rhume
            [0, 1, 0, 1],  # Fatigue
            [1, 1, 0, 1],  # Grippe
            [0, 0, 1, 0],  # Rhume
            [0, 1, 1, 1],  # Grippe
            [1, 0, 0, 0],  # Rhume
        ]
        Y_grippe = [1, 0, 1, 1, 0, 1, 0]
        
        self.clf_grippe = DecisionTreeClassifier()
        self.clf_grippe.fit(X_grippe, Y_grippe)
        
        # Modèle Maladie Cardiaque - BASE DE DONNÉES COMPLÈTE
        heart_data = """63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0
67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,3.0,3.0,2
67.0,1.0,4.0,120.0,229.0,0.0,2.0,129.0,1.0,2.6,2.0,2.0,7.0,1
37.0,1.0,3.0,130.0,250.0,0.0,0.0,187.0,0.0,3.5,3.0,0.0,3.0,0
41.0,0.0,2.0,130.0,204.0,0.0,2.0,172.0,0.0,1.4,1.0,0.0,3.0,0
56.0,1.0,2.0,120.0,236.0,0.0,0.0,178.0,0.0,0.8,1.0,0.0,3.0,0
62.0,0.0,4.0,140.0,268.0,0.0,2.0,160.0,0.0,3.6,3.0,2.0,3.0,3
57.0,0.0,4.0,120.0,354.0,0.0,0.0,163.0,1.0,0.6,1.0,0.0,3.0,0
63.0,1.0,4.0,130.0,254.0,0.0,2.0,147.0,0.0,1.4,2.0,1.0,7.0,2
53.0,1.0,4.0,140.0,203.0,1.0,2.0,155.0,1.0,3.1,3.0,0.0,7.0,1
57.0,1.0,4.0,140.0,192.0,0.0,0.0,148.0,0.0,0.4,2.0,0.0,6.0,0
56.0,0.0,2.0,140.0,294.0,0.0,2.0,153.0,0.0,1.3,2.0,0.0,3.0,0
56.0,1.0,3.0,130.0,256.0,1.0,2.0,142.0,1.0,0.6,2.0,1.0,6.0,2
44.0,1.0,2.0,120.0,263.0,0.0,0.0,173.0,0.0,0.0,1.0,0.0,7.0,0
52.0,1.0,3.0,172.0,199.0,1.0,0.0,162.0,0.0,0.5,1.0,0.0,7.0,0
57.0,1.0,3.0,150.0,168.0,0.0,0.0,174.0,0.0,1.6,1.0,0.0,3.0,0
48.0,1.0,2.0,110.0,229.0,0.0,0.0,168.0,0.0,1.0,3.0,0.0,7.0,1
54.0,1.0,4.0,140.0,239.0,0.0,0.0,160.0,0.0,1.2,1.0,0.0,3.0,0
48.0,0.0,3.0,130.0,275.0,0.0,0.0,139.0,0.0,0.2,1.0,0.0,3.0,0
49.0,1.0,2.0,130.0,266.0,0.0,0.0,171.0,0.0,0.6,1.0,0.0,3.0,0
64.0,1.0,1.0,110.0,211.0,0.0,2.0,144.0,1.0,1.8,2.0,0.0,3.0,0
58.0,0.0,1.0,150.0,283.0,1.0,2.0,162.0,0.0,1.0,1.0,0.0,3.0,0
58.0,1.0,2.0,120.0,284.0,0.0,2.0,160.0,0.0,1.8,2.0,0.0,3.0,1
58.0,1.0,3.0,132.0,224.0,0.0,2.0,173.0,0.0,3.2,1.0,2.0,7.0,3
60.0,1.0,4.0,130.0,206.0,0.0,2.0,132.0,1.0,2.4,2.0,2.0,7.0,4
50.0,0.0,3.0,120.0,219.0,0.0,0.0,158.0,0.0,1.6,2.0,0.0,3.0,0
58.0,0.0,3.0,120.0,340.0,0.0,0.0,172.0,0.0,0.0,1.0,0.0,3.0,0
66.0,0.0,1.0,150.0,226.0,0.0,0.0,114.0,0.0,2.6,3.0,0.0,3.0,0
43.0,1.0,4.0,150.0,247.0,0.0,0.0,171.0,0.0,1.5,1.0,0.0,3.0,0
40.0,1.0,4.0,110.0,167.0,0.0,2.0,114.0,1.0,2.0,2.0,0.0,7.0,3"""
        
        # Parser les données
        X_heart = []
        Y_heart = []
        for line in heart_data.strip().split('\n'):
            values = [float(v) for v in line.split(',')]
            X_heart.append(values[:-1])  # Toutes les colonnes sauf la dernière
            Y_heart.append(1 if values[-1] > 0 else 0)  # 0 = pas de maladie, >0 = maladie
        
        self.clf_heart = DecisionTreeClassifier(max_depth=5, random_state=42)
        self.clf_heart.fit(X_heart, Y_heart)
        self.heart_model_loaded = True
    
    def create_profil_tab(self):
        profil_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(profil_frame, text='👤 Mon Profil')
        
        # Titre
        tk.Label(profil_frame, text="Mon Profil Personnel", 
                font=('Arial', 18, 'bold'), bg='white', fg='#2c3e50').pack(pady=20)
        
        # Container principal
        main_container = tk.Frame(profil_frame, bg='white')
        main_container.pack(fill='both', expand=True, padx=40, pady=20)
        
        # Vérifier si profil existe
        if not self.profil_utilisateur:
            # Formulaire de création de profil
            tk.Label(main_container, text="👋 Bienvenue ! Créez votre profil personnel", 
                    font=('Arial', 14), bg='white', fg='#7f8c8d').pack(pady=20)
            
            form_frame = tk.Frame(main_container, bg='white')
            form_frame.pack(pady=20)
            
            tk.Label(form_frame, text="Nom :", font=('Arial', 12, 'bold'), bg='white').grid(row=0, column=0, sticky='e', pady=12, padx=15)
            self.profil_nom = tk.Entry(form_frame, font=('Arial', 12), width=30)
            self.profil_nom.grid(row=0, column=1, pady=12, padx=15)
            
            tk.Label(form_frame, text="Prénom :", font=('Arial', 12, 'bold'), bg='white').grid(row=1, column=0, sticky='e', pady=12, padx=15)
            self.profil_prenom = tk.Entry(form_frame, font=('Arial', 12), width=30)
            self.profil_prenom.grid(row=1, column=1, pady=12, padx=15)
            
            tk.Label(form_frame, text="Âge :", font=('Arial', 12, 'bold'), bg='white').grid(row=2, column=0, sticky='e', pady=12, padx=15)
            self.profil_age = tk.Spinbox(form_frame, from_=1, to=120, font=('Arial', 12), width=28)
            self.profil_age.grid(row=2, column=1, pady=12, padx=15)
            
            tk.Label(form_frame, text="Sexe :", font=('Arial', 12, 'bold'), bg='white').grid(row=3, column=0, sticky='e', pady=12, padx=15)
            self.profil_sexe = tk.StringVar(value="Homme")
            sexe_frame = tk.Frame(form_frame, bg='white')
            sexe_frame.grid(row=3, column=1, sticky='w', pady=12, padx=15)
            tk.Radiobutton(sexe_frame, text="Homme", variable=self.profil_sexe, value="Homme", bg='white', font=('Arial', 11)).pack(side='left', padx=10)
            tk.Radiobutton(sexe_frame, text="Femme", variable=self.profil_sexe, value="Femme", bg='white', font=('Arial', 11)).pack(side='left', padx=10)
            
            tk.Label(form_frame, text="Groupe sanguin :", font=('Arial', 12, 'bold'), bg='white').grid(row=4, column=0, sticky='e', pady=12, padx=15)
            self.profil_groupe = ttk.Combobox(form_frame, font=('Arial', 12), width=27, 
                                             values=["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
            self.profil_groupe.grid(row=4, column=1, pady=12, padx=15)
            
            tk.Label(form_frame, text="Allergies :", font=('Arial', 12, 'bold'), bg='white').grid(row=5, column=0, sticky='e', pady=12, padx=15)
            self.profil_allergies = tk.Entry(form_frame, font=('Arial', 12), width=30)
            self.profil_allergies.grid(row=5, column=1, pady=12, padx=15)
            tk.Label(form_frame, text="(Séparer par des virgules)", font=('Arial', 9), bg='white', fg='#7f8c8d').grid(row=6, column=1, sticky='w', padx=15)
            
            tk.Button(main_container, text="✅ Créer Mon Profil", command=self.sauvegarder_profil,
                     font=('Arial', 13, 'bold'), bg='#27ae60', fg='white', 
                     padx=40, pady=12, cursor='hand2').pack(pady=30)
        
        else:
            self.afficher_profil(main_container)
    
    def sauvegarder_profil(self):
        """Sauvegarder le profil utilisateur"""
        nom = self.profil_nom.get().strip()
        prenom = self.profil_prenom.get().strip()
        
        if not nom or not prenom:
            messagebox.showwarning("Champs requis", "Le nom et le prénom sont obligatoires !")
            return
        
        self.profil_utilisateur = {
            'nom': nom,
            'prenom': prenom,
            'age': self.profil_age.get(),
            'sexe': self.profil_sexe.get(),
            'groupe_sanguin': self.profil_groupe.get(),
            'allergies': self.profil_allergies.get(),
            'date_creation': datetime.now().strftime("%d/%m/%Y")
        }
        
        messagebox.showinfo("Succès", f"Bienvenue {prenom} {nom} !\nVotre profil a été créé avec succès.")
        
        # Recharger l'onglet profil
        self.notebook.forget(0)
        self.create_profil_tab()
        self.notebook.select(0)
    
    def afficher_profil(self, container):
        """Afficher le profil existant"""
        # Carte de profil
        card = tk.Frame(container, bg='#ecf0f1', relief='ridge', bd=2)
        card.pack(pady=20, padx=50, fill='x')
        
        info_frame = tk.Frame(card, bg='#ecf0f1')
        info_frame.pack(pady=30, padx=40)
        
        tk.Label(info_frame, text=f"👤 {self.profil_utilisateur['prenom']} {self.profil_utilisateur['nom']}", 
                font=('Arial', 20, 'bold'), bg='#ecf0f1', fg='#2c3e50').pack(pady=10)
        
        details = f"""
        Âge: {self.profil_utilisateur['age']} ans
        Sexe: {self.profil_utilisateur['sexe']}
        Groupe sanguin: {self.profil_utilisateur['groupe_sanguin']}
        Allergies: {self.profil_utilisateur['allergies'] if self.profil_utilisateur['allergies'] else 'Aucune'}
        
        Membre depuis le: {self.profil_utilisateur['date_creation']}
        """
        
        tk.Label(info_frame, text=details, font=('Arial', 12), bg='#ecf0f1', 
                justify='left').pack(pady=10)
        
        # Statistiques
        stats_frame = tk.Frame(container, bg='white')
        stats_frame.pack(pady=30)
        
        tk.Label(stats_frame, text="📊 Mes Statistiques", 
                font=('Arial', 16, 'bold'), bg='white', fg='#2c3e50').pack(pady=10)
        
        total_consultations = len(self.historique_consultations)
        grippe_count = len([c for c in self.historique_consultations if c['type'] == 'Grippe/Rhume'])
        heart_count = len([c for c in self.historique_consultations if c['type'] == 'Maladie Cardiaque'])
        
        stats_text = f"""
        Total de consultations: {total_consultations}
        Diagnostics Grippe/Rhume: {grippe_count}
        Diagnostics Cardiaques: {heart_count}
        """
        
        tk.Label(stats_frame, text=stats_text, font=('Arial', 12), bg='white').pack(pady=10)
        
        # Boutons
        buttons = tk.Frame(container, bg='white')
        buttons.pack(pady=20)
        
        tk.Button(buttons, text="✏️ Modifier Profil", command=self.modifier_profil,
                 font=('Arial', 11, 'bold'), bg='#3498db', fg='white', 
                 padx=20, pady=10).pack(side='left', padx=10)
        
        tk.Button(buttons, text="🗑️ Supprimer Profil", command=self.supprimer_profil,
                 font=('Arial', 11, 'bold'), bg='#e74c3c', fg='white', 
                 padx=20, pady=10).pack(side='left', padx=10)
    
    def modifier_profil(self):
        """Modifier le profil"""
        # Recharger le formulaire avec les données actuelles
        self.profil_utilisateur = None
        self.notebook.forget(0)
        self.create_profil_tab()
        self.notebook.select(0)
    
    def supprimer_profil(self):
        """Supprimer le profil"""
        if messagebox.askyesno("Confirmation", 
                              "Voulez-vous vraiment supprimer votre profil ?\nCela supprimera aussi tout votre historique !"):
            self.profil_utilisateur = None
            self.historique_consultations = []
            self.notebook.forget(0)
            self.create_profil_tab()
            self.notebook.select(0)
            messagebox.showinfo("Suppression", "Votre profil a été supprimé.")
    
    def create_historique_tab(self):
        historique_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(historique_frame, text='📋 Historique')
        
        # Titre
        tk.Label(historique_frame, text="Mon Historique de Consultations", 
                font=('Arial', 18, 'bold'), bg='white', fg='#2c3e50').pack(pady=20)
        
        # Container pour le message ou la liste
        self.historique_container = tk.Frame(historique_frame, bg='white')
        self.historique_container.pack(fill='both', expand=True, padx=30, pady=20)
        
        # Afficher le contenu initial
        self.update_historique_display()
    
    def update_historique_display(self):
        """Mettre à jour l'affichage de l'historique"""
        # Effacer le contenu actuel
        for widget in self.historique_container.winfo_children():
            widget.destroy()
        
        if not self.historique_consultations:
            tk.Label(self.historique_container, text="Aucune consultation enregistrée pour le moment.", 
                    font=('Arial', 13), bg='white', fg='#7f8c8d').pack(pady=50)
            tk.Label(self.historique_container, text="Vos diagnostics apparaîtront ici automatiquement.", 
                    font=('Arial', 11), bg='white', fg='#95a5a6').pack()
        else:
            # Zone de texte pour l'historique
            self.historique_text = scrolledtext.ScrolledText(self.historique_container, 
                                                             font=('Courier', 10), 
                                                             wrap=tk.WORD, height=20)
            self.historique_text.pack(fill='both', expand=True)
            
            # Afficher l'historique
            self.historique_text.delete(1.0, tk.END)
            for i, consultation in enumerate(reversed(self.historique_consultations), 1):
                entry = f"""
════════════════════════════════════════════════════════
Consultation #{i}
Date: {consultation['date']}
Type: {consultation['type']}
Diagnostic: {consultation['diagnostic']}
Détails: {consultation.get('details', 'N/A')}
════════════════════════════════════════════════════════

"""
                self.historique_text.insert(tk.END, entry)
            
            self.historique_text.config(state='disabled')
            
            # Bouton export
            tk.Button(self.historique_container, text="💾 Exporter l'Historique", 
                     command=self.exporter_historique,
                     font=('Arial', 12, 'bold'), bg='#3498db', fg='white', 
                     padx=30, pady=10).pack(pady=20)
    
    def exporter_historique(self):
        """Exporter l'historique en fichier texte"""
        try:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".txt",
                filetypes=[("Fichier texte", "*.txt"), ("Tous les fichiers", "*.*")],
                initialfile=f"Historique_Medical_{datetime.now().strftime('%Y%m%d')}.txt"
            )
            
            if file_path:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(f"HISTORIQUE MÉDICAL - {self.profil_utilisateur['prenom']} {self.profil_utilisateur['nom']}\n")
                    f.write(f"Généré le: {datetime.now().strftime('%d/%m/%Y %H:%M')}\n\n")
                    f.write(self.historique_text.get(1.0, tk.END))
                
                messagebox.showinfo("Succès", f"Historique exporté avec succès vers:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Erreur", f"Erreur lors de l'export: {str(e)}")
    
    def create_widgets(self):
        # Titre principal
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill='x')
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(title_frame, text="🏥 SYSTÈME DE DIAGNOSTIC MÉDICAL", 
                              font=('Arial', 20, 'bold'), fg='white', bg='#2c3e50')
        title_label.pack(pady=20)
        
        # Notebook (onglets)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Onglet 0 : Mon Profil
        self.create_profil_tab()
        
        # Onglet 1 : Grippe/Rhume
        self.create_grippe_tab()
        
        # Onglet 2 : Maladie Cardiaque
        self.create_heart_tab()
        
        # Onglet 3 : Historique
        self.create_historique_tab()
    
    def create_grippe_tab(self):
        grippe_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(grippe_frame, text='🤒 Grippe/Rhume')
        
        # Titre
        tk.Label(grippe_frame, text="Diagnostic : Grippe ou Rhume", 
                font=('Arial', 16, 'bold'), bg='white', fg='#2c3e50').pack(pady=20)
        
        # Frame central pour centrer les questions
        center_frame = tk.Frame(grippe_frame, bg='white')
        center_frame.pack(expand=True)
        
        # Frame pour les questions (centré)
        questions_frame = tk.Frame(center_frame, bg='white')
        questions_frame.pack(pady=20)
        
        # Variables
        self.fievre_var = tk.IntVar()
        self.fatigue_var = tk.IntVar()
        self.toux_var = tk.IntVar()
        self.courbatures_var = tk.IntVar()
        
        # Questions centrées
        tk.Label(questions_frame, text="Avez-vous de la fièvre ?", 
                font=('Arial', 13), bg='white').grid(row=0, column=0, sticky='e', padx=20, pady=15)
        radio_frame1 = tk.Frame(questions_frame, bg='white')
        radio_frame1.grid(row=0, column=1, sticky='w', pady=15)
        tk.Radiobutton(radio_frame1, text="Non", variable=self.fievre_var, value=0, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        tk.Radiobutton(radio_frame1, text="Oui", variable=self.fievre_var, value=1, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        
        tk.Label(questions_frame, text="Ressentez-vous de la fatigue ?", 
                font=('Arial', 13), bg='white').grid(row=1, column=0, sticky='e', padx=20, pady=15)
        radio_frame2 = tk.Frame(questions_frame, bg='white')
        radio_frame2.grid(row=1, column=1, sticky='w', pady=15)
        tk.Radiobutton(radio_frame2, text="Non", variable=self.fatigue_var, value=0, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        tk.Radiobutton(radio_frame2, text="Oui", variable=self.fatigue_var, value=1, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        
        tk.Label(questions_frame, text="Avez-vous de la toux ?", 
                font=('Arial', 13), bg='white').grid(row=2, column=0, sticky='e', padx=20, pady=15)
        radio_frame3 = tk.Frame(questions_frame, bg='white')
        radio_frame3.grid(row=2, column=1, sticky='w', pady=15)
        tk.Radiobutton(radio_frame3, text="Non", variable=self.toux_var, value=0, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        tk.Radiobutton(radio_frame3, text="Oui", variable=self.toux_var, value=1, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        
        tk.Label(questions_frame, text="Avez-vous des courbatures ?", 
                font=('Arial', 13), bg='white').grid(row=3, column=0, sticky='e', padx=20, pady=15)
        radio_frame4 = tk.Frame(questions_frame, bg='white')
        radio_frame4.grid(row=3, column=1, sticky='w', pady=15)
        tk.Radiobutton(radio_frame4, text="Non", variable=self.courbatures_var, value=0, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        tk.Radiobutton(radio_frame4, text="Oui", variable=self.courbatures_var, value=1, 
                      bg='white', font=('Arial', 12)).pack(side='left', padx=5)
        
        # Zone de résultat (au milieu)
        self.result_grippe = scrolledtext.ScrolledText(grippe_frame, height=8, width=70, 
                                                       font=('Arial', 11), wrap=tk.WORD)
        self.result_grippe.pack(pady=20, padx=20)
        
        # Frame pour les boutons (en bas)
        buttons_frame = tk.Frame(grippe_frame, bg='white')
        buttons_frame.pack(pady=20)
        
        tk.Button(buttons_frame, text="🔍 DIAGNOSTIQUER", command=self.diagnostiquer_grippe,
                 font=('Arial', 14, 'bold'), bg='#3498db', fg='white', 
                 padx=30, pady=10, cursor='hand2').pack(side='left', padx=10)
        
        tk.Button(buttons_frame, text="🖨️ IMPRIMER", command=self.imprimer_grippe,
                 font=('Arial', 14, 'bold'), bg='#27ae60', fg='white', 
                 padx=30, pady=10, cursor='hand2').pack(side='left', padx=10)
    
    def create_heart_tab(self):
        heart_frame = tk.Frame(self.notebook, bg='white')
        self.notebook.add(heart_frame, text='❤️ Maladie Cardiaque')
        
        # Titre
        tk.Label(heart_frame, text="Diagnostic : Maladie Cardiaque", 
                font=('Arial', 16, 'bold'), bg='white', fg='#2c3e50').pack(pady=15)
        
        # Frame principal avec deux colonnes
        main_container = tk.Frame(heart_frame, bg='white')
        main_container.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Colonne gauche : Formulaire (centré)
        left_frame = tk.Frame(main_container, bg='white')
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Frame pour le canvas et scrollbar
        canvas_container = tk.Frame(left_frame, bg='white')
        canvas_container.pack(fill='both', expand=True)
        
        # Canvas pour scroll (formulaire)
        canvas = tk.Canvas(canvas_container, bg='white', width=400)
        scrollbar = tk.Scrollbar(canvas_container, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='white')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((200, 0), window=scrollable_frame, anchor="n")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Permettre le scroll avec la molette de souris
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Variables
        self.age_var = tk.IntVar(value=50)
        self.sex_var = tk.IntVar(value=1)
        self.cp_var = tk.IntVar(value=1)
        self.trestbps_var = tk.IntVar(value=120)
        self.chol_var = tk.IntVar(value=200)
        self.fbs_var = tk.IntVar(value=0)
        self.restecg_var = tk.IntVar(value=0)
        self.thalach_var = tk.IntVar(value=150)
        self.exang_var = tk.IntVar(value=0)
        self.oldpeak_var = tk.DoubleVar(value=1.0)
        self.slope_var = tk.IntVar(value=0)
        self.ca_var = tk.IntVar(value=0)
        self.thal_var = tk.IntVar(value=2)
        
        # Formulaire (centré dans scrollable_frame)
        fields_frame = tk.Frame(scrollable_frame, bg='white')
        fields_frame.pack(padx=30, pady=10)
        
        row = 0
        
        # Âge
        tk.Label(fields_frame, text="Âge :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=1, to=120, textvariable=self.age_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Sexe
        tk.Label(fields_frame, text="Sexe :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        sex_frame = tk.Frame(fields_frame, bg='white')
        sex_frame.grid(row=row, column=1, sticky='w', pady=8, padx=10)
        tk.Radiobutton(sex_frame, text="Femme", variable=self.sex_var, value=0, bg='white', font=('Arial', 10)).pack(side='left', padx=3)
        tk.Radiobutton(sex_frame, text="Homme", variable=self.sex_var, value=1, bg='white', font=('Arial', 10)).pack(side='left', padx=3)
        row += 1
        
        # Type de douleur thoracique
        tk.Label(fields_frame, text="Type douleur thoracique (0-3) :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=0, to=3, textvariable=self.cp_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Pression artérielle
        tk.Label(fields_frame, text="Pression artérielle (mm Hg) :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=80, to=200, textvariable=self.trestbps_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Cholestérol
        tk.Label(fields_frame, text="Cholestérol (mg/dl) :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=100, to=600, textvariable=self.chol_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Glycémie
        tk.Label(fields_frame, text="Glycémie > 120 mg/dl :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        fbs_frame = tk.Frame(fields_frame, bg='white')
        fbs_frame.grid(row=row, column=1, sticky='w', pady=8, padx=10)
        tk.Radiobutton(fbs_frame, text="Non", variable=self.fbs_var, value=0, bg='white', font=('Arial', 10)).pack(side='left', padx=3)
        tk.Radiobutton(fbs_frame, text="Oui", variable=self.fbs_var, value=1, bg='white', font=('Arial', 10)).pack(side='left', padx=3)
        row += 1
        
        # ECG
        tk.Label(fields_frame, text="ECG au repos (0-2) :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=0, to=2, textvariable=self.restecg_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Fréquence cardiaque max
        tk.Label(fields_frame, text="Fréquence cardiaque max :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=60, to=220, textvariable=self.thalach_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Angine
        tk.Label(fields_frame, text="Angine induite par exercice :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        exang_frame = tk.Frame(fields_frame, bg='white')
        exang_frame.grid(row=row, column=1, sticky='w', pady=8, padx=10)
        tk.Radiobutton(exang_frame, text="Non", variable=self.exang_var, value=0, bg='white', font=('Arial', 10)).pack(side='left', padx=3)
        tk.Radiobutton(exang_frame, text="Oui", variable=self.exang_var, value=1, bg='white', font=('Arial', 10)).pack(side='left', padx=3)
        row += 1
        
        # Dépression ST
        tk.Label(fields_frame, text="Dépression ST :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=0.0, to=10.0, increment=0.1, textvariable=self.oldpeak_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Pente ST
        tk.Label(fields_frame, text="Pente ST (0-2) :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=0, to=2, textvariable=self.slope_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Vaisseaux
        tk.Label(fields_frame, text="Nombre vaisseaux (0-3) :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=0, to=3, textvariable=self.ca_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        # Thalassémie
        tk.Label(fields_frame, text="Thalassémie (1-3) :", font=('Arial', 11, 'bold'), bg='white').grid(row=row, column=0, sticky='e', pady=8, padx=10)
        tk.Spinbox(fields_frame, from_=1, to=3, textvariable=self.thal_var, width=12, font=('Arial', 11)).grid(row=row, column=1, pady=8, padx=10, sticky='w')
        row += 1
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Boutons en bas du left_frame (en dehors du scroll)
        buttons_frame_heart = tk.Frame(left_frame, bg='white')
        buttons_frame_heart.pack(side='bottom', pady=15)
        
        tk.Button(buttons_frame_heart, text="🔍 DIAGNOSTIQUER", command=self.diagnostiquer_heart,
                 font=('Arial', 14, 'bold'), bg='#e74c3c', fg='white', 
                 padx=30, pady=10, cursor='hand2').pack(side='left', padx=5)
        
        tk.Button(buttons_frame_heart, text="🖨️ IMPRIMER", command=self.imprimer_heart,
                 font=('Arial', 14, 'bold'), bg='#27ae60', fg='white', 
                 padx=30, pady=10, cursor='hand2').pack(side='left', padx=5)
        
        # Colonne droite : Zone de résultat
        right_frame = tk.Frame(main_container, bg='white', width=350)
        right_frame.pack(side='right', fill='both', expand=False, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        tk.Label(right_frame, text="RÉSULTAT DU DIAGNOSTIC", 
                font=('Arial', 12, 'bold'), bg='white', fg='#2c3e50').pack(pady=10)
        
        self.result_heart = scrolledtext.ScrolledText(right_frame, height=25, width=40, 
                                                      font=('Arial', 10), wrap=tk.WORD)
        self.result_heart.pack(fill='both', expand=True, padx=10, pady=10)
    
    def diagnostiquer_grippe(self):
        symptomes = np.array([[self.fievre_var.get(), self.fatigue_var.get(), 
                              self.toux_var.get(), self.courbatures_var.get()]])
        prediction = self.clf_grippe.predict(symptomes)
        
        self.result_grippe.delete(1.0, tk.END)
        
        # Info utilisateur
        user_info = ""
        if self.profil_utilisateur:
            user_info = f"{self.profil_utilisateur['prenom']} {self.profil_utilisateur['nom']}\n\n"
        
        if prediction[0] == 1:
            result_text = user_info + "═══════════════════════════════════\n"
            result_text += "🤧 DIAGNOSTIC : GRIPPE\n"
            result_text += "═══════════════════════════════════\n\n"
            result_text += "Recommandations :\n"
            result_text += "• Repos complet\n"
            result_text += "• Boire beaucoup de liquides\n"
            result_text += "• Consultez un médecin si les symptômes persistent\n"
            result_text += "• Évitez le contact avec d'autres personnes\n"
            self.result_grippe.insert(tk.END, result_text)
            self.result_grippe.tag_add("title", "2.0" if self.profil_utilisateur else "1.0", 
                                       "2.end" if self.profil_utilisateur else "1.end")
            self.result_grippe.tag_config("title", foreground="#e74c3c", font=('Arial', 13, 'bold'))
            
            diagnostic_type = "Grippe"
        else:
            result_text = user_info + "═══════════════════════════════════\n"
            result_text += "😷 DIAGNOSTIC : RHUME\n"
            result_text += "═══════════════════════════════════\n\n"
            result_text += "Recommandations :\n"
            result_text += "• Repos léger\n"
            result_text += "• Boissons chaudes (thé, soupe)\n"
            result_text += "• Médicaments en vente libre si nécessaire\n"
            result_text += "• Le rhume guérit généralement en 7-10 jours\n"
            self.result_grippe.insert(tk.END, result_text)
            self.result_grippe.tag_add("title", "2.0" if self.profil_utilisateur else "1.0", 
                                       "2.end" if self.profil_utilisateur else "1.end")
            self.result_grippe.tag_config("title", foreground="#27ae60", font=('Arial', 13, 'bold'))
            
            diagnostic_type = "Rhume"
        
        # Ajouter à l'historique
        consultation = {
            'date': datetime.now().strftime("%d/%m/%Y %H:%M"),
            'type': 'Grippe/Rhume',
            'diagnostic': diagnostic_type,
            'details': f"Fièvre:{self.fievre_var.get()}, Fatigue:{self.fatigue_var.get()}, Toux:{self.toux_var.get()}, Courbatures:{self.courbatures_var.get()}"
        }
        self.historique_consultations.append(consultation)
        
        # Mettre à jour l'onglet historique s'il existe
        self.update_historique_display()
    
    def diagnostiquer_heart(self):
        patient_data = [[self.age_var.get(), self.sex_var.get(), self.cp_var.get(), 
                        self.trestbps_var.get(), self.chol_var.get(), self.fbs_var.get(),
                        self.restecg_var.get(), self.thalach_var.get(), self.exang_var.get(),
                        self.oldpeak_var.get(), self.slope_var.get(), self.ca_var.get(), 
                        self.thal_var.get()]]
        
        prediction = self.clf_heart.predict(patient_data)
        
        self.result_heart.delete(1.0, tk.END)
        
        # Info utilisateur
        user_info = ""
        if self.profil_utilisateur:
            user_info = f"{self.profil_utilisateur['prenom']} {self.profil_utilisateur['nom']}\n\n"
        
        if prediction[0] == 1:
            result_text = user_info + "═══════════════════════════════════\n"
            result_text += "⚠️ PRÉSENCE PROBABLE DE MALADIE CARDIAQUE\n"
            result_text += "═══════════════════════════════════\n\n"
            result_text += "⚠️ IMPORTANT : Consultez immédiatement un cardiologue\n"
            result_text += "pour des examens complémentaires approfondis.\n"
            self.result_heart.insert(tk.END, result_text)
            self.result_heart.tag_add("title", "2.0" if self.profil_utilisateur else "1.0", 
                                      "2.end" if self.profil_utilisateur else "1.end")
            self.result_heart.tag_config("title", foreground="#e74c3c", font=('Arial', 12, 'bold'))
            
            diagnostic_type = "Maladie cardiaque détectée"
        else:
            result_text = user_info + "═══════════════════════════════════\n"
            result_text += "✅ PAS DE MALADIE CARDIAQUE DÉTECTÉE\n"
            result_text += "═══════════════════════════════════\n\n"
            result_text += "Recommandations :\n"
            result_text += "• Maintenez un mode de vie sain\n"
            result_text += "• Contrôles médicaux réguliers\n"
            self.result_heart.insert(tk.END, result_text)
            self.result_heart.tag_add("title", "2.0" if self.profil_utilisateur else "1.0", 
                                      "2.end" if self.profil_utilisateur else "1.end")
            self.result_heart.tag_config("title", foreground="#27ae60", font=('Arial', 12, 'bold'))
            
            diagnostic_type = "Pas de maladie cardiaque"
        
        # Ajouter à l'historique
        consultation = {
            'date': datetime.now().strftime("%d/%m/%Y %H:%M"),
            'type': 'Maladie Cardiaque',
            'diagnostic': diagnostic_type,
            'details': f"Age:{self.age_var.get()}, PA:{self.trestbps_var.get()}, Chol:{self.chol_var.get()}"
        }
        self.historique_consultations.append(consultation)
        
        # Mettre à jour l'onglet historique s'il existe
        self.update_historique_display()
    
    def imprimer_grippe(self):
        """Imprimer le diagnostic de grippe/rhume"""
        contenu = self.result_grippe.get(1.0, tk.END).strip()
        
        if not contenu:
            messagebox.showwarning("Aucun diagnostic", "Veuillez d'abord effectuer un diagnostic avant d'imprimer.")
            return
        
        # Créer une fenêtre d'impression
        print_window = tk.Toplevel(self.root)
        print_window.title("Aperçu avant impression - Diagnostic Grippe/Rhume")
        print_window.geometry("700x600")
        
        # Contenu à imprimer
        text_area = tk.Text(print_window, font=('Courier', 10), wrap=tk.WORD, padx=20, pady=20)
        text_area.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Ajouter l'en-tête
        date_now = datetime.now().strftime("%d/%m/%Y %H:%M")
        header = f"""
════════════════════════════════════════════════════════
        SYSTÈME DE DIAGNOSTIC MÉDICAL
        Diagnostic: Grippe ou Rhume
        Date: {date_now}
════════════════════════════════════════════════════════

SYMPTÔMES DÉCLARÉS:
  • Fièvre: {'Oui' if self.fievre_var.get() == 1 else 'Non'}
  • Fatigue: {'Oui' if self.fatigue_var.get() == 1 else 'Non'}
  • Toux: {'Oui' if self.toux_var.get() == 1 else 'Non'}
  • Courbatures: {'Oui' if self.courbatures_var.get() == 1 else 'Non'}

{contenu}

════════════════════════════════════════════════════════

⚠️ AVERTISSEMENT: 
Ce diagnostic est généré par un système automatisé à but 
éducatif uniquement. Il ne remplace pas une consultation 
médicale professionnelle. Consultez un médecin pour un 
diagnostic et un traitement appropriés.

════════════════════════════════════════════════════════
"""
        text_area.insert(1.0, header)
        text_area.config(state='disabled')
        
        # Bouton pour sauvegarder en fichier texte
        def save_and_print():
            try:
                file_path = filedialog.asksaveasfilename(
                    defaultextension=".txt",
                    filetypes=[("Fichier texte", "*.txt"), ("Tous les fichiers", "*.*")],
                    initialfile=f"Diagnostic_Grippe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                )
                
                if file_path:
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(text_area.get(1.0, tk.END))
                    messagebox.showinfo("Succès", f"Le diagnostic a été enregistré dans:\n{file_path}\n\nVous pouvez maintenant l'ouvrir et l'imprimer depuis votre explorateur de fichiers.")
                    print_window.destroy()
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur lors de l'enregistrement: {str(e)}")
        
        # Copier dans le presse-papiers
        def copy_to_clipboard():
            try:
                self.root.clipboard_clear()
                self.root.clipboard_append(text_area.get(1.0, tk.END))
                messagebox.showinfo("Copié", "Le diagnostic a été copié dans le presse-papiers.\nVous pouvez le coller (Ctrl+V) dans Word ou un autre logiciel pour l'imprimer.")
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur lors de la copie: {str(e)}")
        
        button_frame = tk.Frame(print_window)
        button_frame.pack(pady=10)
        
        tk.Button(button_frame, text="💾 Enregistrer", command=save_and_print,
                 font=('Arial', 11, 'bold'), bg='#27ae60', fg='white', 
                 padx=15, pady=8).pack(side='left', padx=5)
        
        tk.Button(button_frame, text="📋 Copier", command=copy_to_clipboard,
                 font=('Arial', 11, 'bold'), bg='#3498db', fg='white', 
                 padx=15, pady=8).pack(side='left', padx=5)
        
        tk.Button(button_frame, text="❌ Fermer", command=print_window.destroy,
                 font=('Arial', 11, 'bold'), bg='#e74c3c', fg='white', 
                 padx=15, pady=8).pack(side='left', padx=5)
    
    def imprimer_heart(self):
        """Imprimer le diagnostic de maladie cardiaque"""
        contenu = self.result_heart.get(1.0, tk.END).strip()
        
        if not contenu:
            messagebox.showwarning("Aucun diagnostic", "Veuillez d'abord effectuer un diagnostic avant d'imprimer.")
            return
        
        # Créer une fenêtre d'impression
        print_window = tk.Toplevel(self.root)
        print_window.title("Aperçu avant impression - Diagnostic Maladie Cardiaque")
        print_window.geometry("700x700")
        
        # Contenu à imprimer avec scroll
        frame = tk.Frame(print_window)
        frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        text_area = tk.Text(frame, font=('Courier', 9), wrap=tk.WORD, padx=15, pady=15)
        scrollbar = tk.Scrollbar(frame, command=text_area.yview)
        text_area.configure(yscrollcommand=scrollbar.set)
        
        text_area.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Ajouter l'en-tête
        date_now = datetime.now().strftime("%d/%m/%Y %H:%M")
        header = f"""
════════════════════════════════════════════════════════
        SYSTÈME DE DIAGNOSTIC MÉDICAL
        Diagnostic: Maladie Cardiaque
        Date: {date_now}
════════════════════════════════════════════════════════

INFORMATIONS PATIENT:
  • Âge: {self.age_var.get()} ans
  • Sexe: {'Homme' if self.sex_var.get() == 1 else 'Femme'}
  • Type de douleur thoracique: {self.cp_var.get()}
  • Pression artérielle: {self.trestbps_var.get()} mm Hg
  • Cholestérol: {self.chol_var.get()} mg/dl
  • Glycémie à jeun > 120: {'Oui' if self.fbs_var.get() == 1 else 'Non'}
  • ECG au repos: {self.restecg_var.get()}
  • Fréquence cardiaque max: {self.thalach_var.get()} bpm
  • Angine induite: {'Oui' if self.exang_var.get() == 1 else 'Non'}
  • Dépression ST: {self.oldpeak_var.get()}
  • Pente ST: {self.slope_var.get()}
  • Nombre de vaisseaux: {self.ca_var.get()}
  • Thalassémie: {self.thal_var.get()}

{contenu}

════════════════════════════════════════════════════════

⚠️ AVERTISSEMENT IMPORTANT: 
Ce diagnostic est généré par un système automatisé à but 
éducatif uniquement. Il ne remplace EN AUCUN CAS une 
consultation médicale professionnelle. 

En cas de suspicion de maladie cardiaque, consultez 
IMMÉDIATEMENT un cardiologue pour des examens 
complémentaires (ECG, échocardiographie, etc.).

════════════════════════════════════════════════════════
"""
        text_area.insert(1.0, header)
        text_area.config(state='disabled')
        
        # Bouton pour sauvegarder en fichier texte
        def save_and_print():
            try:
                file_path = filedialog.asksaveasfilename(
                    defaultextension=".txt",
                    filetypes=[("Fichier texte", "*.txt"), ("Tous les fichiers", "*.*")],
                    initialfile=f"Diagnostic_Cardiaque_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                )
                
                if file_path:
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(text_area.get(1.0, tk.END))
                    messagebox.showinfo("Succès", f"Le diagnostic a été enregistré dans:\n{file_path}\n\nVous pouvez maintenant l'ouvrir et l'imprimer depuis votre explorateur de fichiers.")
                    print_window.destroy()
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur lors de l'enregistrement: {str(e)}")
        
        # Copier dans le presse-papiers
        def copy_to_clipboard():
            try:
                self.root.clipboard_clear()
                self.root.clipboard_append(text_area.get(1.0, tk.END))
                messagebox.showinfo("Copié", "Le diagnostic a été copié dans le presse-papiers.\nVous pouvez le coller (Ctrl+V) dans Word ou un autre logiciel pour l'imprimer.")
            except Exception as e:
                messagebox.showerror("Erreur", f"Erreur lors de la copie: {str(e)}")
        
        button_frame = tk.Frame(print_window)
        button_frame.pack(pady=10)
        
        tk.Button(button_frame, text="💾 Enregistrer", command=save_and_print,
                 font=('Arial', 11, 'bold'), bg='#27ae60', fg='white', 
                 padx=15, pady=8).pack(side='left', padx=5)
        
        tk.Button(button_frame, text="📋 Copier", command=copy_to_clipboard,
                 font=('Arial', 11, 'bold'), bg='#3498db', fg='white', 
                 padx=15, pady=8).pack(side='left', padx=5)
        
        tk.Button(button_frame, text="❌ Fermer", command=print_window.destroy,
                 font=('Arial', 11, 'bold'), bg='#e74c3c', fg='white', 
                 padx=15, pady=8).pack(side='left', padx=5)

# Lancer l'application
if __name__ == "__main__":
    root = tk.Tk()
    app = DiagnosticMedicalApp(root)
    root.mainloop()
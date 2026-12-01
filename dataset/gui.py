import os
import glob
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt

# Mapping for the files
ACTIVITY_MAPPING = {
    0: "0_move_boxes.csv", 1: "1_work_on_computer.csv", 2: "2_sort_items.csv",
    3: "3_writing.csv", 4: "4_whiteboard_drawing.csv", 5: "5_disassemble_fan.csv",
    6: "6_use_phone.csv", 7: "7_assemble_cart.csv", 8: "8_shred_paper.csv"
}

ACTIVITIES = [f"{k}: {v.replace('.csv', '').split('_', 1)[1].replace('_', ' ').title()}" for k, v in ACTIVITY_MAPPING.items()]
SESSIONS = ["session_1_dense", "session_2_batteryless"]

class HARViewerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Human Activity Recognition Data Viewer")
        
        # Center the GUI window
        window_width = 1200
        window_height = 800
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        
        center_x = int((screen_width / 2) - (window_width / 2))
        center_y = int((screen_height / 2) - (window_height / 2))
        self.root.geometry(f"{window_width}x{window_height}+{center_x}+{center_y}")
        
        self.data = {}
        self.twin_axes = []
        self.create_widgets()
        
    def create_widgets(self):
        # ---------------- Control Panel ----------------
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)
        
        self.btn_load = tk.Button(control_frame, text="Select Dataset Folder", command=self.load_dataset, bg="#2ecc71", fg="white", font=("Arial", 10, "bold"))
        self.btn_load.pack(side=tk.LEFT, padx=5)
        
        self.lbl_status = tk.Label(control_frame, text="No dataset loaded.", fg="red", font=("Arial", 10, "italic"))
        self.lbl_status.pack(side=tk.LEFT, padx=10)
        
        tk.Label(control_frame, text="Subject:").pack(side=tk.LEFT, padx=(15, 2))
        self.combo_subject = ttk.Combobox(control_frame, state="disabled", width=12)
        self.combo_subject.pack(side=tk.LEFT, padx=5)
        self.combo_subject.bind("<<ComboboxSelected>>", self.on_selection_change)
        
        tk.Label(control_frame, text="Activity:").pack(side=tk.LEFT, padx=(15, 2))
        self.combo_activity = ttk.Combobox(control_frame, state="disabled", values=ACTIVITIES, width=22)
        self.combo_activity.pack(side=tk.LEFT, padx=5)
        self.combo_activity.bind("<<ComboboxSelected>>", self.on_selection_change)
        
        # ---------------- Plotting Area ----------------
        self.plot_frame = tk.Frame(self.root)
        self.plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        self.fig, self.axes = plt.subplots(4, 2, figsize=(12, 8), sharex='col')
        self.fig.subplots_adjust(left=0.05, right=0.94, top=0.92, bottom=0.08, hspace=0.3, wspace=0.2)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)
        self.toolbar.update()
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)

    def load_dataset(self):
        folder_selected = filedialog.askdirectory(title="Select the main dataset folder")
        if not folder_selected:
            return
            
        self.lbl_status.config(text="Loading data into memory, please wait...", fg="blue")
        self.root.update_idletasks()
        self.data = {}
        
        try:
            subject_folders = glob.glob(os.path.join(folder_selected, "Subject_*"))
            if not subject_folders:
                raise ValueError("No folders matching 'Subject_*' found in selected directory.")
                
            for sub_path in subject_folders:
                subject_name = os.path.basename(sub_path)
                self.data[subject_name] = {}
                for act_id in ACTIVITY_MAPPING.keys():
                    self.data[subject_name][act_id] = {session: None for session in SESSIONS}
                
                for session in SESSIONS:
                    session_path = os.path.join(sub_path, session)
                    if os.path.exists(session_path):
                        for act_id, file_name in ACTIVITY_MAPPING.items():
                            file_path = os.path.join(session_path, file_name)
                            if os.path.exists(file_path):
                                self.data[subject_name][act_id][session] = pd.read_csv(file_path)
            
            subjects = sorted(list(self.data.keys()), key=lambda x: int(x.split('_')[1]))
            
            self.combo_subject.config(values=subjects, state="readonly")
            self.combo_subject.current(0)
            self.combo_activity.config(state="readonly")
            self.combo_activity.current(0)
            
            self.lbl_status.config(text=f"Loaded {len(subjects)} subjects successfully!", fg="green")
            self.update_plots()
            
        except Exception as e:
            messagebox.showerror("Error Loading Data", f"An error occurred:\n{str(e)}")
            self.lbl_status.config(text="Loading failed.", fg="red")

    def on_selection_change(self, event):
        self.update_plots()

    def update_plots(self):
        subject = self.combo_subject.get()
        activity_index = self.combo_activity.current()
        
        if not subject or activity_index == -1:
            return
            
        for twin in self.twin_axes:
            twin.remove()
        self.twin_axes.clear()
            
        for row in self.axes:
            for ax in row:
                ax.clear()
                
        body_parts = ["Left_Wrist", "Right_Wrist", "Left_Leg", "Right_Leg"]
        session1_df = self.data[subject][activity_index]["session_1_dense"]
        session2_df = self.data[subject][activity_index]["session_2_batteryless"]
        
        for i, part in enumerate(body_parts):
            # --- LEFT COLUMN: SESSION 1 DENSE (with Accelerometer & Voltage twin axis) ---
            ax_s1 = self.axes[i, 0]
            ax_s1.grid(True, linestyle='--', alpha=0.6)
            
            if session1_df is not None and not session1_df.empty:
                timestamps = session1_df["Timestamp"].values
                lines_to_legend = []
                
                line_x, = ax_s1.plot(timestamps, session1_df[f"{part}_X"], alpha=0.5, label="X")
                line_y, = ax_s1.plot(timestamps, session1_df[f"{part}_Y"], alpha=0.5, label="Y")
                line_z, = ax_s1.plot(timestamps, session1_df[f"{part}_Z"], alpha=0.5, label="Z")
                ax_s1.set_ylabel(f"{part}\n(m/s²)")
                lines_to_legend.extend([line_x, line_y, line_z])
                
                ax_s1_right = ax_s1.twinx()
                self.twin_axes.append(ax_s1_right)
                
                voltage_col = f"{part}_V"
                if voltage_col in session1_df.columns:
                    line_v, = ax_s1_right.plot(timestamps, session1_df[voltage_col], label="V", color="black", linewidth=1.2)
                    ax_s1_right.set_ylabel("Voltage (V)", color="black")
                    ax_s1_right.tick_params(axis='y', labelcolor="black")
                    lines_to_legend.append(line_v)
                
                if i == 0:
                    ax_s1.set_title(f"Session 1: Dense ({subject})", pad=25)
                    labels = [l.get_label() for l in lines_to_legend]
                    leg = ax_s1_right.legend(lines_to_legend, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=len(lines_to_legend), framealpha=0.6)
                    leg.set_zorder(99)
            else:
                ax_s1.text(0.5, 0.5, "No Data Available", ha='center', va='center')
                ax_s1.set_ylabel(f"{part}\n(m/s²)")
                if i == 0:
                    ax_s1.set_title(f"Session 1: Dense ({subject})", pad=25)

            # --- RIGHT COLUMN: SESSION 2 BATTERYLESS (Accelerometer only) ---
            ax_s2 = self.axes[i, 1]
            ax_s2.grid(True, linestyle='--', alpha=0.6)
            ax_s2.set_ylabel(f"{part}\n(m/s²)")
            
            if session2_df is not None and not session2_df.empty:
                s2_timestamps = session2_df["Timestamp"].values
                
                line_tx_x, = ax_s2.plot(s2_timestamps, session2_df[f"{part}_X"], alpha=0.7, label="X")
                line_tx_y, = ax_s2.plot(s2_timestamps, session2_df[f"{part}_Y"], alpha=0.7, label="Y")
                line_tx_z, = ax_s2.plot(s2_timestamps, session2_df[f"{part}_Z"], alpha=0.7, label="Z")
                
                if i == 0:
                    ax_s2.set_title(f"Session 2: Batteryless ({subject})", pad=25)
                    lines_test = [line_tx_x, line_tx_y, line_tx_z]
                    labels_test = [l.get_label() for l in lines_test]
                    leg_test = ax_s2.legend(lines_test, labels_test, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, framealpha=0.6)
                    leg_test.set_zorder(99)
            else:
                ax_s2.text(0.5, 0.5, "No Data Available", ha='center', va='center')
                if i == 0:
                    ax_s2.set_title(f"Session 2: Batteryless ({subject})", pad=25)
                
            if i == 3:
                ax_s1.set_xlabel("Time (s)")
                ax_s2.set_xlabel("Time (s)")

        self.toolbar.update()
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = HARViewerGUI(root)
    root.mainloop()
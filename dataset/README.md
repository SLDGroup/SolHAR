
# SolHAR Dataset (Solar Human Activity Recognition Dataset)

Dataset for *Learning with Batteryless Sensors: Rethinking AI for Energy-Driven Data*

This folder contains the anonymized raw dataset collected during our IRB-approved laboratory study along with python code to assist with visualizing and creating a PyTorch dataset.

Below we provide the details of the data collection protocol along with documentation of the dataset (best viewed with an editor that can render markdown).

---

## Study Protocol
Here we outline the study protocol.

### Participants 
For this dataset we recruited 15 subjects (8 male and 7 female) from the Austin community. The participants mainly consisted of students and faculty from the University of Texas at Austin. All participants were above the age of 18 and in reasonnably good health (no mobility impairments). 
- *This study targeted adult participants who are currently students at the University of Texas at Austin  or adults that are part of the University of Texas at Austin community or the surrounding Austin area. This includes students, faculty, staff, and other individuals who frequent the UT Austin campus. The primary rationale for this target population is practical accessibility and safety, as data collection took place on campus in the Engineering Education and Research Center (EER) building.*
- *The final sample of 15 participants balances inter-participant variability with practical constraints related to time, personnel, and equipment. Existing **multisensor** human activity recognition datasets (Opportunity, DSADS, PAMAP2) commonly include approximately 4–15 participants, providing a reasonable basis for capturing variation in movement patterns for benchmarking and method development.*

### Hardware Used
For this study we used 4 custom built solar-powered accelerometer sensors as shown in the image below. Each sensor is identical and has the following components on a custom printed circuit board (PCB): a low-power accelerometer (BMA400), a Bluetooth Low Energy (BLE) module (nRF52832 MCU), energy storage capacitors, a power management circuit (DFM8001 PMIC), a coin battery, jumpers (to enable/disable the battery), and a small solar panel. The PCB is enclosed in a 3D printed case with a velcro strap to support a wearable form factor. The sensors were worn on the wrists and feet as shown on the right side of the image.  

![prototype](./images/prototype.png)

The sensors can operate in two modes: *batteryless mode*, which reflects the intended deployment scenario, and *battery-powered mode*, which enables continuous reference data collection. Although both modes use the same sensing and energy-harvesting hardware, they serve complementary research purposes.

### Sensor Modes

**1. Batteryless mode**  
In this mode, the sensor operates exclusively on energy harvested from the solar panel. Specifically, the PMIC boosts the voltage of the solar panel to charge the capacitors. When the capacitor voltage reaches 2.3V the PMIC exits *cold-start* mode and starts powering the MCU and accelerometer. The MCU will periodically check the voltage on the storage capacitor and sleep otherwise. When the voltage is above a threshold (energy required to acquire a data packet), the MCU will collect 8 samples of data from the accelerometer and advertise them over BLE. The sensor's operation therefore depends on both the available harvested energy and the energy required to acquire a packet of data. If the capacitor voltage drops below 2.2V, the PMIC will stop powering the PCB and enter cold-start mode. An Android phone acts as the central receiver, scanning for BLE advertisements from the wearable sensors. Not all advertised packets are received, given that BLE advertising broadcasts in a *best effort* mode.

The *batteryless mode* uses a **fixed**, opportunistic *data acquisition policy*: whenever sufficient energy is available, the sensor senses an 8 sample packet and advertises it. Thus, the *batteryless mode* provides a concrete deployment baseline and captures the sensing behavior of a truly batteryless device.

However, different data-acquisition policies may allocate the available energy differently. For example, a policy might conserve energy for future observations or use previously acquired accelerometer samples to decide when to collect additional data. **Because the acquisition policy determines which data is observed, the dataset collected under a single policy cannot, by itself, support comparison of alternative policies**. Each sensor-level acquisition policy will result in the collection of a different sparse, asynchronous data stream at the central edge device.

Consequently, researchers using only the batteryless data can train and evaluate activity-recognition models on the sparse, asynchronous packets collected by the fixed policy, but cannot directly assess how alternative acquisition policies would change the observed data or affect recognition performance. Evaluating these alternatives requires a reference recording of the entire accelerometer data stream and the amount of energy harvested at each time step. This motivates the complementary battery-powered data-collection mode described next.

**2. Battery-powered mode**  
In battery-powered mode, the device is powered by a coin battery while its solar energy-harvesting circuit remains active. The battery powers the MCU and acceleromter for continuous data collection. The battery functions independently of the PMIC and storage capacitors and is **NOT** charged by the solar panel. Instead, the solar panel charges the capacitors via the PMIC as in the batteryless mode. **Note:** the PMIC can only charge the capacitors to 2.7V. Thus, the capacitors need to be discharged to continually capture the energy harvesting state. We do this by briefly activating an LED whenver the capacitor voltage approaches 2.7V. We deactivate the LED when the voltage approaches 2.3V to prevent the PMIC from going back into cold-start. 

Since the MCU is constantly powered, it collects continuous X-Y-Z data from the accelerometer at 25Hz. To capture the energy harvesting state, the MCU also samples the voltage on the storage capacitor at 25Hz to create a synchronized voltage and acceleromter data stream. From the voltage signal, we can estimate the energy harvested at each time step as shown [below](#energy-trace).

The purpose of this mode is to provide a continuous reference recording for evaluating alternative data-acquisition policies. Future research can use these synchronized traces to emulate batteryless operation under different candidate acquisition policies. By applying alternative policies to the same recorded motion and energy conditions, future research can investigate how different strategies for allocating limited energy affect the data collected and the resulting human activity recognition performance. The battery-powered mode therefore enables the study of not only activity recognition from sparse, asynchronous data, but also the acquisition policies that determine which data gets observed.

**3. Complementary Roles of the Two Modes**

The two operating modes address distinct but complementary research questions:

- **Battery-powered mode provides continuous reference measurements.** It captures a dense motion trace alongside the harvested-energy signal, enabling researchers to investigate how alternative acquisition policies might affect the data available for human activity recognition.

- **Batteryless mode provides deployment-realistic measurements.** It captures the sparse, asynchronous data produced by an actual energy-harvesting sensor operating under the fixed opportunistic acquisition policy. It also enables validation of the behavior and performance of acquisition strategies under real batteryless operating conditions.

Together, the two modes provide both a reference for studying alternative energy-aware acquisition strategies and real-world data demonstrating the constraints of batteryless sensing. This combination enables research not only on activity recognition from real batteryless sensor data, but also on the design and evaluation of the policies that determine which data a batteryless sensor can observe in the first place.

### Data Collection
During the study we collected data in two sessions as shown in the image below. In each session, the subject carried out 9 indoor activities in our lab space. These activities are outlined in [this table](#activity-table).
![sessions](./images/sessions.png)

The activities were selected as a practical testbed for studying human activity recognition under sparse, asynchronous multisensor data streams. Rather than using generic activities like walking or sitting, we chose indoor work-related tasks that involve diverse body movements, interactions with objects, and combinations of fine-grained hand movements and larger body motions. The activities were chosen to (i) require information from multiple sensors to distinguish activities, (ii) require observations over several seconds, making recognition sensitive to the amount and timing of data collected, and (iii) expose sensors to different lighting conditions creating heterogeneous energy availability across sensors. Together, these characteristics make the activities a challenging and practical testbed for investigating how sparse sensing and asynchronous observations affect activity recognition. The activity set is intended to provide a diverse set of tasks for evaluating these challenges.

In the first session the sensors were configured to their battery-powered mode. Subjects carried out each activity for 2.5 minutes each. Before each activity, we explained the goal of the task and let the subject carry out the activity however it felt natural (see the descriptions in [the activity table](#activity-table)).

After the first session, the subjects removed the sensors and were given a 5 minute break. During this break, we configured the sensors into their batteryless mode. For the second session, the subjects repeated the 9 activities but only for 1.5 minutes each.

To minimize participant fatigue and maintain engagement, we designed the data collection protocol to take no more than one hour per participant. Explaining and switching between activities took around 30 seconds. Across nine activities over the two sessions, this amounted to 45 minutes of data collection ((2.5+.5)*9 + (1.5+.5) *9). An additional five-minute break, along with time for questions and setup at the beginning and end of the study, kept the total duration within one hour. We allocated more time (2.5 minutes) to the battery-powered session because its continuous motion and energy-harvesting traces support a broader range of research, including the evaluation of alternative data-acquisition policies and activity-recognition models. In contrast, the batteryless session captures sparse, asynchronous observations under a fixed acquisition policy, primarily supporting research on activity recognition using data collected under realistic batteryless operating conditions.

## Dataset Format
We now provide documentation of the collected dataset and explain how it is formatted and how to use it.

### Folder Structure (in raw_data folder)
The dataset is organized in the following folder structure, with each subject having a folder per session and a separate .csv file for each activity.
```text
./raw_data
├── Subject_1/
│   ├── Session_1_dense/
│   │   ├── 0_move_boxes.csv
│   │   ├── 1_work_on_computer.csv
│   │   └── ...
│   └── Session_2_batteryless/
│       ├── 0_move_boxes.csv
│       ├── 1_work_on_computer.csv
│       └── ...
├── Subject_2/
│   ├── Session_1_dense/
│   └── Session_2_batteryless/
...
└── Subject_n/

```

* **`Subject_X/`**: Directory for each of the 15 participants in the study.
* **`Session_1_dense/`**: Data from **Session 1** (battery-powered mode, dense sampling).
* **`Session_2_batteryless/`**: Data from **Session 2** (batteryless mode, sparse, asynchronous data).

---

### File Naming Convention

CSV files within both `Session_1_dense/` and `Session_2_batteryless/` folders follow the format:

`{Activity_Index}_{Activity_Name}.csv`

Each file corresponds to a specific activity performed by the subject (2.5 minutes per activity in `Session_1_dense` and 1.5 minutes per activity in `Session_2_batteryless`).


This table outlines the class map and activity descriptions:
<a id="activity-table"></a>
| Index | Activity | Image | Description |
| :---: | :--- | :---: | :--- |
| 0 | Move Boxes | ![move_boxes](images/0_move_boxes.png) | Two tables on opposite sides of a room had mutiple numbered squares corresponding to destination locations for boxes. The boxes were numbered and initially scrambled. Subjects had to move boxes across the room to the corresponding destination locations. *Given that subjects had to find the destination locations, this task involved a combination of standing, walking, and arm movement over time.*|
| 1 | Work on Computer| ![work_on_computer](images/1_work_on_computer.png) | Subjects were provided with a list of questions on a piece of paper. They were instructed to search the questions online and then copy the answers into a text editor. *This task involved typing and mouse movement while seated at a desk.*|
| 2 | Sort Items | ![sort_items](images/2_sort_items.png) | A set of small boxes were numbered from 1 to 12. Each box contained a piece of paper with a number from 1 to 12. The papers were initially scrambled. The subjects were required to sort the papers so that they were placed into the box with the corresponding number while standing at a table. *This task involved arm movement and some leg movement while standing at a table.* |
| 3 | Writing | ![writing](images/3_writing.png) | Subjects were given a printed article, a pen, and a blank sheet of paper. They were instructed to transcribe the article text onto the paper (i.e., write the text from the article onto the blank paper using the pen) while seated at a desk. *This task involved moving the arm to write.* |
| 4 | Whiteboard Drawing | ![whiteboard_drawing](images/4_whiteboard_drawing.png) | Subjects were given a whiteboard marker and a reference diagram drawn on one half of the whiteboard. They were instructed to either copy this diagram or draw anything of their choosing while standing at the whiteboard. *This task involved arm movement while drawing.*|
| 5 | Disassemble Fan | ![disassemble_fan](images/5_disassemble_fan.png) | Subjects were provided a screwdriver and a fan with multiple screws. They were instructed to disassemble the fan by unscrewing all of the screws while standing at a table. *This task involved arm movement to manipulate the screwdriver and fan pieces.*|
| 6 | Use Phone | ![use_phone](images/6_use_phone.png) | Subjects were told to stand and use their phone however they wanted to. *This task involved little to no movement as subjects stood in place.*|
| 7 | Assemble Cart | ![assemble_cart](images/7_assemble_cart.png) | Subjects were given a set of plastic parts and a picture of an assembled cart. They were instructured to assemble the parts by connecting them together while standing at a table. *This task involved arm movement and some leg movement while standing at a table.*|
| 8 | Shred Paper | ![shred_paper](images/8_shred_paper.png) | Subjects were provided with paper that needed to be recycled. They were instructed to shred the papers into pieces by hand while standing over a recycling bin. *This task involved arm movement to hold and shred the paper.*|

---

### Data Schema & File Format

Four sensors were placed on the participant's body: **Left Wrist**, **Right Wrist**, **Left Leg**, and **Right Leg**.

#### 1. Session 1 (`Subject_X/Session_1_dense/*.csv`)

Sampled at **25 Hz** in a battery-powered mode.

| Column Name | Type | Units / Description |
| --- | --- | --- |
| `Timestamp` | Float | Seconds (starts from `0`) |
| `{Sensor}_X`, `{Sensor}_Y`, `{Sensor}_Z` | Float | Accelerometer readings along X, Y, and Z axes |
| `{Sensor}_V` | Float | Capacitor voltage in Volts (range: 2.2V – 2.7V) |
| `{Sensor}_uJ` | Float | Energy *harvested* in microjoules (uJ), divide by 1,000,000 to convert to Joules (J) |

*Note: `{Sensor}` represents `Left_Wrist`, `Right_Wrist`, `Left_Leg`, or `Right_Leg`.*

#### 2. Session 2 (`Subject_X/Session_2_batteryless/*.csv`)

Collected in **batteryless mode**, where sensors only transmit data when sufficient energy is harvested ($V_{\text{ADC}} > 1.55\text{V}$, checked at 2 Hz).

| Column Name | Type | Units / Description |
| --- | --- | --- |
| `Timestamp` | Float | Seconds (starts from `0`) |
| `{Sensor}_X`, `{Sensor}_Y`, `{Sensor}_Z` | Float | Accelerometer readings along X, Y, and Z axes |

> **Important Note:**
> * **Voltage and Energy columns are omitted** in the `Session_2_batteryless/` directory because sensors were operating in a purely batteryless mode. Thus, only the sparse, asynchronous packets are available
> * **Empty rows / gaps** in the CSV files represent periods where the sensor was in an idle state harvesting energy before it has a sufficient amount to  to transmit a packet.

### <a id="energy-trace"></a>Deriving the Energy Harvesting Trace $E^{\text{H}}_k$
Within the `raw_data/` folder there is a python script called `extract_energy_harvested.py`. This script estimates the energy harvested per timestep from the dense voltage signal of each sensor. 

Recall from the paper, the DFM8001 PMIC stops charging the capacitors at 2.7 V. Thus, when the capacitors approach this value, we use a bleeder LED to discharge them back down to around 2.3 V which is above the cold-start threshold. This cycling enables to capture a voltage signal from which we can estimate the energy harvested at each time step.

The process involves three steps:

1. **Find the charging cycles:** since we want to estimate the energy harvested, we only care about when the capacitor is charging. The script first detects the start and end of the charge periods. The blue and red dots in the image below show the start and end of the charging cycles for the black voltage signal of one sensor.
![charging_cycles](images/charge_cycles.png)

2. **Smoothen the charging cycles:** since the voltage signal is noisy, estimating the energy harvested per timestep using $\frac{1}{2}C(V_{k+1}-V_{k})$ using the raw signal would result in a poor estimate. The green signal in the image below shows the smoothed voltage during the charging period.
![charging_cycles](images/smoothed_voltage.png)

3. **Calculate the Energy Harvested:** using the smoothed green signal we calculate the energy harvested per timestep via $E_k^{\text{H}}=\frac{1}{2}C(V_{k+1}-V_{k})$. Since there is still some accumulated error, we normalize the values based on the total energy harvested in a charging cycle (using the blue and red endpoints). We also fill the discontinuity during the discharge period with the average value of $E_k^{\text{H}}$ in the previous five time steps. The top plot shows $E_k^{\text{H}}$, the energy harvested at each timestep. The bottom plot shows the accumulated energy over the entire signal duration. As an estimate of the average harvesting power, we have 6000uJ / 180 sec $\approx$ 33uW.
![charging_cycles](images/harvested_energy.png)

Finally, this energy harvesting trace $E_k^{\text{H}}$ gets inserted into the `*.csv` files as a `{Sensor}_uJ` column.

### Visualizing the Dataset
To visualize the dataset (acceleromter and voltage signals), we provide another python script called gui.py. As shown below, this will open a simple graphical user interface (GUI) where the dataset folder can be selected. The data from Session 1 and Session 2 will be displayed in the left and right plots respectively for the specified subject and activity. Dropdown bars are provided to select the desired subject and activity as shown below.
![dataset_viewer](images/dataset_viewer.png)

### PyTorch Dataset Class
The python file dataset.py contains code to create a PyTorch dataset from the Session_1_dense data as well as the Session_2_batteryless data.
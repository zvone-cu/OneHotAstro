'''
Created: 2026.04.05 

To enable runing under venv (enabling 'activate' script) in windows OS, for nonpermament solution (this session)  run in Powershel as admin:
>Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

or more permanently:
>Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

'''
import numpy as np
import os
import sys
import matplotlib.pyplot as plt

# Minimal required number of samples per profession for statistical processing
minimumSamples=12   


def load_data(file_path):
    """
    Parses the .HOR data file to count planetary occurrences in zodiac signs for each profession.
    Returns:
    - counts: 3D array (professions, planets, zodiac signs)
    - persons_per_prof: array with total sample counts per profession
    - unique_profs: list of supported profession names
    """
    unique_profs = [
        "arhitekt", "filozof", "foto-model", "glumac", "kompozitor",
        "pjesnik", "pjevač", "političar", "porno-glumac", "režiser",
        "slikar", "sportaš", "tv-voditelj", "vojnik", "znanstvenik"
    ]
    prof_to_idx = {prof: i for i, prof in enumerate(unique_profs)}
    
    # Initialize 3D array: 15 professions, 10 planets, 12 zodiac signs
    counts = np.zeros((15, 10, 12), dtype=int)
    persons_per_prof = np.zeros(15, dtype=int)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 13: # Basic validation of line format
                continue
            
            prof_name = parts[0]
            if prof_name not in prof_to_idx:
                continue
            
            prof_idx = prof_to_idx[prof_name]
            persons_per_prof[prof_idx] += 1
            
            try:
                # Planetary positions (degrees) are the last 11 values, we process the first 10
                planets_data = [float(x) for x in parts[-11:]]
                for planet_idx in range(10):
                    degree = planets_data[planet_idx]
                    # Convert 360 degrees to 12 zodiac signs (30 degrees each)
                    sign_idx = int(degree // 30)
                    if sign_idx >= 12: # Handle edge cases for exactly 360
                        sign_idx = 11
                    counts[prof_idx, planet_idx, sign_idx] += 1
            except ValueError:
                continue
                
    return counts, persons_per_prof, unique_profs

def plot_deviations(profession, p_idx, deviations, planet_names, sign_names):
    print(f"\n[ PLOTTING RELATIVE DEVIATIONS FOR PROFESSION: {profession.upper()} ]")
    #plt.style.use('seaborn-v0_8-darkgrid') 

    # Define colors for each zodiac sign based on element
    # Fire: Ari, Leo, Sag -> Red
    # Earth: Tau, Vir, Cap -> Brown
    # Air: Gem, Lib, Aqu -> Light Blue
    # Water: Can, Sco, Pis -> Green
    colors = ['red', 'tan', 'lightblue', 'lightgreen', 'red', 'tan', 'lightblue', 'lightgreen', 'red', 'tan', 'lightblue', 'lightgreen']

    # Create profession-specific subfolder in results
    prof_folder = os.path.join('results', 'statistic', profession.lower())
    if not os.path.exists(prof_folder):
        os.makedirs(prof_folder)

    for i in range(10): # Iterate through each planet
        fig, ax = plt.subplots(figsize=(10, 6))

        # Multiply by 100 for percentage
        y_values = deviations[p_idx, i, :] * 100

        ax.bar(sign_names, y_values, color=colors)
        ax.axhline(0, color='black', linestyle='-', linewidth=0.8) # Reference line at 0

        ax.set_xlabel("Zodiac Signs")
        ax.set_ylabel("Relative Deviation (%)")
        ax.set_title(f"Profession: {profession.upper()} - Planet: {planet_names[i]}")
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()

        # Save the plot into the profession-specific subfolder
        plot_filename = os.path.join(prof_folder, f"{(i+1):02d}_{planet_names[i].lower()}_deviation.png")
        plt.savefig(plot_filename)
        print(f"Plot saved to {plot_filename}")

        plt.close(fig) # Close the figure to free memory

    print("\nAll plots generated and saved.")

def display_profession_stats(profession, counts, deviations, professions_list, plots):
    if profession not in professions_list:
        print(f"Profession '{profession}' not found in data.")
        return

    p_idx = professions_list.index(profession)
    planet_names = ["Sunce", "Mjesec", "Merkur", "Venera", "Mars", "Jupiter", "Saturn", "Uran", "Neptun", "Pluton"]
    sign_names = ["Ari", "Tau", "Gem", "Can", "Leo", "Vir", "Lib", "Sco", "Sag", "Cap", "Aqu", "Pis"]

    print(f"\n{'='*80}")
    print(f" STATISTICS FOR PROFESSION: {profession.upper()} ")
    print(f"{'='*80}")

    # Display Absolute Counts
    print(f"\nTotal person count: {np.sum(counts[p_idx, 0, :])}")
    print(f"Mean planet count per sign: {np.sum(counts[p_idx, 0, :])/12.:.2f}")
    
    print(f"\n[ ABSOLUTE COUNTS ({profession.upper()} planet distribution in Zodiac Signs) ]")
    header = "Planet  | " + " ".join([f"{s:>4}" for s in sign_names])
    print(header)
    print("-" * len(header))
    for i in range(10):
        row = f"{planet_names[i]:<7} | " + " ".join([f"{counts[p_idx, i, j]:>4}" for j in range(12)])
        print(row)

    # Display Relative Deviations
    print(f"\n[ RELATIVE DEVIATIONS ({profession.upper()} planet distribution in Zodiac Signs) ]")
    print("Formula: (count of planet in sign - mean planet count per sign) / mean planet count per sign")
    header = "\nPlanet  | " + " ".join([f"{s:>6}" for s in sign_names])
    print(header)
    print("-" * len(header))
    for i in range(10):
        row = f"{planet_names[i]:<7} | " + " ".join([f"{deviations[p_idx, i, j]:>6.2f}" for j in range(12)])
        print(row)

    # Display Max and Min Deviations Report
    print(f"\n[ MAX AND MIN DEVIATIONS for {profession.upper()}]")
    print(f"{'Planet':<7} | {'Highest Deviation':<30} | {'Lowest Deviation':<30}")
    print("-" * 75)
    for i in range(10):
        total_planet_count = np.sum(counts[p_idx, i, :])
        mean_planet_count = total_planet_count/12.
        
        max_idx = np.argmax(deviations[p_idx, i, :])
        min_idx = np.argmin(deviations[p_idx, i, :])
        
        max_val = deviations[p_idx, i, max_idx] * 100
        min_val = deviations[p_idx, i, min_idx] * 100
        
        max_abs = counts[p_idx, i, max_idx]
        min_abs = counts[p_idx, i, min_idx]
        
        max_str = f"{sign_names[max_idx]} ({max_val:>+6.1f}%) [{max_abs}/{mean_planet_count:.2f}]"

        min_str = f"{sign_names[min_idx]} ({min_val:>+6.1f}%) [{min_abs}/{mean_planet_count:.2f}]"

        print(f"{planet_names[i]:<7} | {max_str:<30} | {min_str:<30}")

    # Call the plotting function
    if plots:
        plot_deviations(profession, p_idx, deviations, planet_names, sign_names)


def main(profession_name=None, plots=False):
    data_file = 'data/TRAIN_DATA.HOR'
    if not os.path.exists(data_file):
        print(f"File {data_file} not found.")
        return

    # Ensure results directory exists
    if not os.path.exists('results'):
        os.makedirs('results')

    counts, persons_per_prof, professions = load_data(data_file)
    
    # Display overall data summary
    print("\n" + "="*40)
    print(" OVERALL DATA SUMMARY (Samples per Profession) ")
    print("="*40)
    for i, prof in enumerate(professions):
        print(f"{prof:<15} : {persons_per_prof[i]:>4} samples")
    print("="*40)

    # Calculate relative deviation from uniform distribution
    # Formula: (Actual Count - Expected Mean) / Expected Mean
    # This shows how much a planetary position in a sign deviates from statistical randomness (8.33% expectation per sign)
    deviations = np.zeros((15, 10, 12), dtype=float)
    for p_idx in range(15):
        total = persons_per_prof[p_idx]
        if total > 0:
            expected_per_sign = total / 12.0
            # Broadcast the mean to all planets/signs for the current profession
            deviations[p_idx] = (counts[p_idx] - expected_per_sign) / expected_per_sign

    # Determine which target professions to process based on function parameters or command-line arguments
    target_profs = []
    if profession_name:
        if profession_name == 'all':
            target_profs = professions
        else:
            target_profs = [profession_name]
    elif len(sys.argv) > 1:
        if sys.argv[1] == 'all':
            target_profs = professions
        else:
            target_profs = [sys.argv[1]]
    else:
        # Default to all available professions if no specific request is made
        target_profs = professions

    # Process statistics and generate visualizations for each selected profession
    for prof in target_profs:
        p_idx = professions.index(prof)
        count = persons_per_prof[p_idx]
        # Skip professions with too few samples to avoid misleading statistical noise
        if count < minimumSamples:
            print(f"\nSkipping profession '{prof.upper()}': insufficient data ({count} samples, minimum {minimumSamples} required).")
            continue
        display_profession_stats(prof, counts, deviations, professions, plots)

if __name__ == "__main__":
    #main()    
    #main(plots=False) 
    main(plots=True)      
    #main("all",)
    #main("filozof")
    #main("filozof", False)
    #main("filozof", True)

    

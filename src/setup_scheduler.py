import os
import sys
import subprocess

def register_windows_task():
    """
    Registers a Windows Scheduled Task to run the ingestion script every 30 minutes.
    Uses the absolute path of the current python executable to prevent environment mismatches.
    """
    python_exe = sys.executable
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main_script = os.path.join(project_root, "src", "main.py")
    
    # Task Name
    task_name = "HyperlocalWeatherIngest"
    
    # Command to schedule task every 30 minutes
    # Using /sc minute /mo 30 triggers every 30 minutes.
    # /F forces creation and overwrites existing tasks of the same name.
    # Runs under the current logged-in user context (does not require admin).
    cmd = [
        "schtasks", "/Create",
        "/SC", "MINUTE",
        "/MO", "30",
        "/TN", task_name,
        "/TR", f'"{python_exe}" "{main_script}" --ingest',
        "/F"
    ]
    
    print(f"Executing: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("Success! Windows Task Scheduler registered successfully.")
        print(result.stdout)
        
        # Configure advanced settings for robust local execution (running on battery and starting when available)
        ps_cmd = [
            "powershell", "-Command",
            f'$task = Get-ScheduledTask -TaskName "{task_name}"; '
            '$task.Settings.DisallowStartIfOnBatteries = $false; '
            '$task.Settings.StopIfGoingOnBatteries = $false; '
            '$task.Settings.StartWhenAvailable = $true; '
            '$task.Settings.WakeToRun = $true; '
            'Set-ScheduledTask -InputObject $task'
        ]
        print(f"Applying robust task settings via PowerShell...")
        ps_result = subprocess.run(ps_cmd, capture_output=True, text=True)
        if ps_result.returncode == 0:
            print("Successfully configured task to run on battery power and catch up on missed runs!")
        else:
            print("Warning: Failed to apply advanced task settings.")
            print(ps_result.stderr)
            
        print(f"The task will trigger every 30 minutes to fetch live weather data and log forecasts.")
        return True
    except subprocess.CalledProcessError as e:
        print("Error: Failed to register Windows Scheduled Task.")
        print(e.stderr)
        print("\nFallback instructions: You can manually create a task in Windows Task Scheduler:")
        print(f"  Program/Script: {python_exe}")
        # Let's keep it clean
        return False

if __name__ == "__main__":
    register_windows_task()

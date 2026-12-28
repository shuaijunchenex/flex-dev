from __future__ import annotations

# Init startup path, change current path to startup python file folder
#-----------------------------------------------------------------
import os
import sys
from startup_init import startup_init_path

startup_init_path(os.path.dirname(os.path.abspath(__file__)), ["..", "../..", "../../.."])
#-----------------------------------------------------------------

from pathlib import Path

from flex.ml_utils import console
from flex.ml_utils.model_utils import ModelUtils
from risk_validation.entry import RiskValidationEntry

g_app = RiskValidationEntry()


def main(config_path: str):
    # Load app config set from yaml file
    g_app.load_app_config(config_path)
    general = g_app.get_app_object("general")["general"]

    # Logs go to the study's output folder, never into the repository
    log_path = str(Path(general["output_root"]) / general["study"] / "log") + "/"
    console.set_console_logger(log_path=log_path, log_name="console_trace")
    console.set_exception_logger(log_path=log_path, log_name="exception_trace")
    console.set_debug_logger(log_path=log_path, log_name="debug_trace")
    console.enable_console_log(True)
    console.enable_exception_log(True)
    console.enable_debug_log(False)

    g_app.run(str(ModelUtils.accelerator_device()))
    return


if __name__ == "__main__":
    #Initial console options
    console.set_log_level("all")  # Log level: error > warn > ok > info > out > all
    console.set_debug(False)

    console.out("SFL risk validation")
    console.out("======================= PROGRAM BEGIN ==========================")
    main(sys.argv[1] if len(sys.argv) > 1 else "./config.yaml")
    console.out("\n======================= PROGRAM END ============================")

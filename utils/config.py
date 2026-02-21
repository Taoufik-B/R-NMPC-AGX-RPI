import configparser
import yaml
import os
import logging
import glob
from utils.logger import get_logger

logger = get_logger(__name__)

class Config:
   def __init__(self, path=None) -> None:
      self.path = path
      if path:
        self.data = self._load_yaml_config()

   def _load_yaml_config(self):
    with open(self.path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)
    
    def generate_test_scenarios(scenarios, path):
        with open(path, 'w') as f:
            yaml.dump(scenarios, f)

if __name__ == '__main__':
    cp_config = Config(f"config/sc_basic#/sc_basic#050.yaml")
    if cp_config.data:
       data={}
       params = cp_config.data['NMPC.params']
       for param in params['fixed']:
           param_data = yaml.load(open(f"config/sc_basic#/sc_basic_cst#{param}.yaml"), Loader=yaml.FullLoader)
           data.update(param_data)
       var_data = params['variable']
      #  print(var_data)
       for var in var_data:
            logger.debug(f"Variable: {var}")
            data.update(var)

    logger.debug(f"Config data: {data}")
    # print(data["NMPC.internals"])
    # def merge_yaml_files(file_paths, output_path):
    #   merged_data = {}
    #   for file_path in file_paths:
    #     with open(file_path) as f:
    #       data = yaml.load(f, Loader=yaml.FullLoader)
    #       merged_data.update(data)
        
    #   with open(output_path, 'w') as f:
    #     yaml.dump(merged_data, f)

    # # Example usage
    # file_paths = glob.glob("config/sc_basic#/*.yaml")
    # output_path = "merged_config.yaml"
    # merge_yaml_files(file_paths, output_path)
    # cp_config = Config(output_path)
    
    # print(cp_config.data)
    pass
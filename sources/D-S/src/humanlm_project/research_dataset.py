"""Loaded only inside the restored VERL runtime, never by local plan commands."""
from recipe.humanlm.state_dataset import StateDataset
from humanlm_project.research_adapters import make_dataset_class
ResearchStateDataset = make_dataset_class(StateDataset)

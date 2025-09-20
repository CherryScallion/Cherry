import torch
from src.models import CherryFusionNet


def main():
	B, C = 1, 64
	# synthetic inputs matching preprocessor outputs
	time_x = torch.randn(B, C, 250)
	chan_x = torch.randn(B, C, 500)
	freq_x = torch.randn(B, C, 32, 16)

	model = CherryFusionNet(c_channels=C, hidden_dim=64, fmri_channels=30)
	model.eval()
	with torch.no_grad():
		out = model(time_x, chan_x, freq_x)
	print("Output shape:", tuple(out.shape))


if __name__ == "__main__":
	main()






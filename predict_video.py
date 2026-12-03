import argparse
import cv2

from pathlib import Path
from prototypes.bird_model import BirdModel
from utils.visualization import draw_prediction



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Annotation script")
    parser.add_argument("-input_video", type=str, help="Path to input video")
    parser.add_argument("-output_video", type=str, help="Path to output video")
    args = parser.parse_args()

    bird_model = BirdModel()

    input_video_path = Path(args.input_video)

    if args.output_video is not None:
        output_video_path = Path(args.output_video)
    else:
        output_video_path = input_video_path.with_name(f"{input_video_path.stem}_result{input_video_path.suffix}")


    cap = cv2.VideoCapture(input_video_path)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    if not cap.isOpened():
        print(f"Error: could not open {input_video_path}")
        exit()

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        prediction = bird_model.predict(frame)
        draw_image = draw_prediction(frame, prediction)
        video_writer.write(draw_image)

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
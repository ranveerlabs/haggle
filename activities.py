from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


prompts = {
    'code': [
        'programming source code in a code editor',
        'Visual Studio Code with syntax highlighted lines of code',
        'Python and JavaScript programming in a dark IDE',
        'writing computer software'
    ],
    'terminal': [
        'Linux terminal window with shell commands',
        'running a program in a command prompt',
        'black terminal displaying build errors'
    ],
    'design': [
        'a Figma design project',
        'Blender 3D modeling software',
        'designing a circuit board in KiCad',
        'an illustration in graphics editing software',
        'CAD engineering software'
    ],
    'gamedev': [
        'Unity editor for game development',
        'making a game in Godot engine',
        'Roblox Studio editor',
        'Scratch visual programming blocks',
        'editing a pixel art sprite'
    ],
    'docs': [
        'software documentation in a web browser',
        'a stack overflow programming question',
        'reading a technical tutorial',
        'programming API reference documentation'
    ],
    'github': [
        'a GitHub repository on the GitHub website',
        'GitHub source code',
        'reviewing a pull request'
    ],
    'ai': [
        'a conversation with ChatGPT about code',
        'Claude AI chatbot website',
        'an AI programming assistant'
    ],
    'app': [
        'a website under development in the local browser',
        'testing a website layout',
        'browser devtools on a web page'
    ],
    'productivity': [
        'a word processor and text document',
        'spreadsheet with data',
        'notes for a project',
        'project management dashboard'
    ],
    'printing': [
        'a webcam live feed of a 3D printer printing',
        'a 3d printer nozzle extruding plastic onto the print bed',
        'a camera monitoring a 3D print in progress',
        'a close up video of a CNC machine working',
        '3d printer timelapse in a dark room'
    ]
}


@torch.inference_mode()
def encode(model, tokenize):
    vectors = []
    for activity, descriptions in prompts.items():
        prefixes = ['', 'a screenshot of ']
        if activity != 'printing':
            prefixes.append('a screen recording of ')
        captions = [prefix + text for text in descriptions for prefix in prefixes]
        features = model.encode_text(tokenize(captions), normalize=True)
        vectors.append(F.normalize(features.mean(0), dim=0))
    return torch.stack(vectors).numpy()


if __name__ == '__main__':
    import open_clip

    model = open_clip.create_model('ViT-B-32', pretrained='laion2b_s34b_b79k')
    vectors = encode(model.eval(), open_clip.get_tokenizer('ViT-B-32'))
    np.save(Path(__file__).with_suffix('.npy'), vectors)
